"""
analysis.py
===========

VBN (Visual Behavior Neuropixels) 数据分析，合并了以下几部分：

  PART 1 — 群体活动分析报告（V1为主）
      condition-dependent spike-order热图、rank-order dissimilarity、
      spontaneous population firing rate（Familiar vs Novel）、
      spontaneous vs evoked correlation结构对比、sparseness对比。

  TEST 1 — 外推残差解码（Extrapolation-residual decoding）
      在真实change-detection trial上检验：VISp神经元60-100ms的"第二波"
      活动，除了对20-60ms前馈信号的线性外推，是否还携带额外信息
      （图像身份/change-vs-no-change）。

  TEST 2 — change vs no-change的残差效应对比
      Test 1的直接后续：按局部预测是否被打破（change vs no-change）分组，
      各自独立重跑一遍Test 1的残差解码流程，比较两组效应量。

  TEST 3 — 正交子空间可视化
      用几何方式重新展示Test 1的发现：在残差空间里，"图像身份轴"和
      "change轴"是否近似正交。

  TEST 4 — 群体活动轨迹与排序热图可视化
      支持任意脑区（VISp/丘脑/海马）的低维轨迹图、按peak-latency排序的
      PSTH热图、轨迹端头距离曲线。

--------------------------------------------------------------------
使用前提
--------------------------------------------------------------------
先跑完 vbn_extraction.py，确认 OUTPUT_DIR 下已经有 unit_master_table.csv、
session_manifest.csv 和 session_cache/。本文件不重新连S3，只读本地缓存
(TEST 4额外会直接读原始NWB文件，用于覆盖unit_master_table.csv里没有提取
过的脑区，见TEST 4小节说明)。

--------------------------------------------------------------------
运行方式
--------------------------------------------------------------------
    python analysis.py

PART 1在文件加载时就会跑完（沿用原来notebook风格，一路往下执行），
产出的csv存到 OUTPUT_DIR 下，图存到 FIGURE_DIR（即 OUTPUT_DIR/"figures"）
下，已存在的结果会被直接读取、跳过重算。TEST 1-4 的实际运行入口在文件
底部的 `if __name__ == "__main__":` 里，按顺序执行，也是各自跳过已有
结果、不重复计算。

想只跑某一部分，注释掉 `__main__` 块里不需要的部分即可；PART 1的执行
在模块顶层，无法单独跳过，如果只想跑TEST 1-4，可以把PART 1那一整段
搬到一个函数里再按需调用（这里为了保持和原始代码风格一致未做拆分）。
"""

from functools import lru_cache
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from scipy import stats
from scipy.spatial.distance import mahalanobis
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import accuracy_score
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
from tqdm import tqdm

warnings.filterwarnings("ignore")

from vbn_extraction import (
    OUTPUT_DIR, VERSION_DIR as RAW_CACHE_DIR,
    load_session_cache, bin_spikes_population, exponential_smooth,
    rank_order_dissimilarity,
    lifetime_sparseness, population_sparseness,
    get_spontaneous_windows, population_firing_rates_in_window,
    get_actually_cached_session_ids,
)

FIGURE_DIR = OUTPUT_DIR / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 脑区分组：PART 1、TEST 4都要按分组名/单个acronym/acronym列表筛选神经元，
# 这里统一定义一次。
# ============================================================
STRUCTURE_GROUPS = {
    "cortex": ["VISp"],
    "thalamus": ["LP", "LGd", "LGv"],
    "hippocampus": ["CA1", "CA2", "CA3", "DG", "SUB", "ProS"],
}


def _as_structure_list(structures):
    """支持三种输入：分组名字符串(如'hippocampus')、单个acronym字符串
    (如'VISp')、或acronym列表——统一转成acronym列表。"""
    if isinstance(structures, str):
        if structures in STRUCTURE_GROUPS:
            return STRUCTURE_GROUPS[structures]
        return [structures]
    return list(structures)


# ============================================================
# TEST 1-4 共用的分析参数
# ============================================================
EARLY_WINDOW = (0.020, 0.060)   # 20-60 ms: 前馈volley
LATE_WINDOW = (0.060, 0.100)    # 60-100 ms: 候选"第二波"

DEFAULT_STRUCTURES = ["VISp"]   # 主要分析对象；可扩展到其它视觉区

N_SPLITS_DECODE = 5             # 解码用StratifiedKFold折数
N_SPLITS_EXTRAPOLATE = 5        # 外推回归用KFold折数
N_PERMUTATIONS = 50             # 残差解码的permutation null次数
RANDOM_STATE = 0

MIN_TRIALS_PER_IMAGE = 8        # 单张图像至少要有这么多trial才纳入身份解码
MIN_NEURONS = 10                # session/脑区里至少要有这么多神经元才继续

SESSIONS = pd.read_csv(
    OUTPUT_DIR / "session_manifest.csv"
)["ecephys_session_id"].tolist()


# ============================================================
# 数据读取适配器：接到 vbn_extraction.py 生成的本地缓存
# (session_manifest.csv / unit_master_table.csv / session_cache/*.csv,h5)，
# 通过 load_session_cache() 直接读，不重新连S3/AllenSDK。TEST 1-4都用这几个
# 函数取数据；PART 1有自己单独的一套读取函数(get_session_structure_data)，
# 见下面PART 1小节说明。
# ============================================================

_UNIT_MASTER_CACHE = None


def _get_unit_master():
    """加载一次unit_master_table.csv并缓存在内存里(是很小的元数据表，
    不是spike数据，缓存代价很低)。"""
    global _UNIT_MASTER_CACHE
    if _UNIT_MASTER_CACHE is None:
        _UNIT_MASTER_CACHE = pd.read_csv(OUTPUT_DIR / "unit_master_table.csv", index_col=0)
    return _UNIT_MASTER_CACHE


# ============================================================
# PART 1: 群体活动分析报告（V1为主）
# ============================================================
#
# 复现/汇总以下几部分结果：
#   1. Condition-dependent spike-order 热图（change/no-change、当前图像、
#      前一张图像三种分组，各自按peak-latency排序）
#   2. Rank-order dissimilarity 跨条件统计（D = 1 - Spearman rho）
#   3. Spontaneous population firing rate：Familiar vs Novel
#   4. Spontaneous vs Evoked correlation 结构对比
#   5. Spontaneous vs Evoked sparseness 对比
#
# 数据读取用自己的一套函数(get_session_structure_data等)，直接从
# unit_master_table.csv + load_session_cache()按脑区筛选，跟下面
# TEST 1-4用的get_unit_table/get_spike_times是两条独立但都合法的路径——
# 这里只需要unit_master_table.csv里已经提取过的脑区，不需要TEST 4那样
# 现读任意脑区的NWB数据。
#
# 本节代码在模块加载时就会执行完(沿用原notebook风格，不放进
# `if __name__ == "__main__":`)；已经算过的csv/图会被跳过，不重新计算。

@lru_cache(maxsize=None)
def _load_session_cache_cached(session_id):
    """给load_session_cache包一层进程内缓存。同一个session现在会被不止一个
    脑区提取调用(比如VISp一次、hippocampus一次)，这样spikes.h5只读一次，
    不用每个脑区都重新读一遍磁盘。"""
    return load_session_cache(session_id)


def get_session_structure_data(session_id, unit_master, structures="VISp"):
    """通用版：返回这个session里，指定脑区的 unit_ids / trials / spike_times /
    epochs。任何一部分缺失就返回None，调用方自己判断要不要跳过。

    用法举例：
        get_session_structure_data(sid, unit_master, structures="VISp")
        get_session_structure_data(sid, unit_master, structures="hippocampus")
        get_session_structure_data(sid, unit_master, structures="thalamus")
        get_session_structure_data(sid, unit_master, structures=["LP", "LGd"])
    """
    cache_data = _load_session_cache_cached(session_id)
    if "trials" not in cache_data or "spike_times" not in cache_data:
        return None

    structure_list = _as_structure_list(structures)
    sel_units = unit_master[
        (unit_master["ecephys_session_id"] == session_id)
        & (unit_master["structure_acronym"].isin(structure_list))
    ]
    unit_ids = [uid for uid in sel_units.index.tolist() if uid in cache_data["spike_times"]]
    if len(unit_ids) == 0:
        return None

    return dict(
        unit_ids=unit_ids,
        trials=cache_data["trials"],
        spike_times=cache_data["spike_times"],
        epochs=cache_data.get("epochs", None),
        units_meta=sel_units.loc[unit_ids],
        structure=structures,
    )


def get_session_v1_data(session_id, unit_master):
    """向后兼容：等价于 get_session_structure_data(..., structures="VISp")。
    保留这个名字是因为下面很多cell还在直接调用它，这样不用逐个改。"""
    return get_session_structure_data(session_id, unit_master, structures="VISp")


def list_available_structures(unit_master, session_id=None):
    """诊断用：看看unit_master里实际有哪些结构、每个结构多少神经元
    （可选：只看某一个session）。建议先跑一下，确认STRUCTURE_GROUPS里的
    acronym（尤其是hippocampus和thalamus那几个）跟你数据里实际存在的一致，
    比如某些session可能没有海马、或者丘脑核团的命名跟预期不同。"""
    df = unit_master if session_id is None else unit_master[unit_master["ecephys_session_id"] == session_id]
    return df["structure_acronym"].value_counts()


def compute_binned_matrix(spike_times_dict, unit_ids, start, end, bin_width):
    """把 [start, end) 这段连续时间切成固定宽度的bin，返回每个神经元每个bin的
    发放计数，形状 (n_units, n_bins)。用于"相关结构"类分析"""
    n_bins = int(np.floor((end - start) / bin_width))
    if n_bins < 2:
        return None
    edges = start + np.arange(n_bins + 1) * bin_width
    mat = np.zeros((len(unit_ids), n_bins))
    for i, uid in enumerate(unit_ids):
        st = spike_times_dict.get(uid, np.array([]))
        counts, _ = np.histogram(st, bins=edges)
        mat[i] = counts
    return mat


def pairwise_correlation_matrix(binned_matrix):
    """(n_units, n_bins) -> (n_units, n_units) Pearson相关矩阵。"""
    return np.corrcoef(binned_matrix)


def upper_triangle_values(mat):
    iu = np.triu_indices_from(mat, k=1)
    return mat[iu]


def compare_correlation_structures(corr_a, corr_b):
    """比较两个相关矩阵的"结构"是否相似：把上三角(每对神经元一个值)拉平，
    两两对应算Pearson r。返回 (r, p, values_a, values_b)。"""
    va, vb = upper_triangle_values(corr_a), upper_triangle_values(corr_b)
    valid = np.isfinite(va) & np.isfinite(vb)
    if valid.sum() < 3:
        return np.nan, np.nan, va, vb
    r, p = pearsonr(va[valid], vb[valid])
    return r, p, va[valid], vb[valid]



# 给一批trial的起始时间，返回 (n_units, n_time) 的、按trial平均+指数平滑后的
# PSTH，供rank_order_dissimilarity比较两个条件的peak-latency排序用。
def condition_trace(spike_times, unit_ids, event_times, window, bin_width=0.001):
    if len(event_times) == 0:
        return None
    tensor = bin_spikes_population(spike_times, unit_ids, event_times, window=window, bin_width=bin_width)
    avg = tensor.mean(axis=1)  # (n_units, n_bins)
    return exponential_smooth(avg)



# ============================================================
# 读取提取好的数据(unit_master_table / session_manifest)
# ============================================================

unit_master = _get_unit_master()
session_manifest = pd.read_csv(OUTPUT_DIR / "session_manifest.csv")

valid_session_ids = get_actually_cached_session_ids(session_manifest)
session_manifest = session_manifest[
    session_manifest["ecephys_session_id"].isin(valid_session_ids)
].copy()

print(f"\n共有 {len(valid_session_ids)} 个session已下载并可用于分析：")
print(valid_session_ids)




# ============================================================
# Report第1部分：Condition-dependent spike-order 热图 (复现Chen 2026 Fig.2)
# ============================================================

"""
每个session，对每种条件下符合要求的trial随机取50个做平均+平滑，构成图里的一行。

B/C行(当前图像/前一张图像分组)目前不做"控制变量"（即不固定另一张图不变）——
如果加上这个控制，符合条件的trial可能只剩个位数，暂不采用。

make_condition_dependent_figure支持任意脑区(structures参数，默认"VISp")，
标题、ylabel、保存的文件名都会带上脑区标签，避免不同脑区的图互相覆盖。
"""

# ============================================================
# 配置
# ============================================================
PRE_PAD_SEC = 0.05
BIN_WIDTH_SEC = 0.001
STIM_DURATION_SEC = 0.25
RESPONSE_WINDOW_SEC = (0.15, 0.75)   # AllenSDK官方文档："150-750 ms after the change time"
RANDOM_STATE_FIGURE = 0
MIN_VALID_TRIALS = 5                 # 众数筛选后trial数太少就放弃这个session/条件

N_TRIALS_FIXED = 50                  # 图注: averaged across 50 trials
SMOOTH_WINDOW_MS = 10                # 图注: sliding exponential filter window length
SMOOTH_TAU_MS = 20                   # 图注: time constant


# ============================================================
# 变长窗口 + 众数长度筛选
# ============================================================
def build_variable_length_tensor(spike_times_dict, unit_ids, trials_subset,
                                  pre_pad=PRE_PAD_SEC, bin_width=BIN_WIDTH_SEC,
                                  min_valid_trials=MIN_VALID_TRIALS):
    """
    把这个session里active block(block0)的每一次flash，都切出"从这次flash开始
    (往前留50ms) 到 下一次flash开始"这么长的一段spike数据，1ms一个bin，堆成一个三维矩阵。
    return:
    - tensor:（n_neuron, n_trial, n_bin)
    - valid_row_idx: tensor里的trial原本是trials_subset里的第几行，方便后面筛选is_change/image_name这些
    - window_duration_sec：50ms + 750ms = 800ms
    """
    starts = trials_subset["start_time"].values
    if len(starts) < 2:
        return None, None, None

    gaps = np.diff(starts)
    n_bins_gap = np.floor(gaps / bin_width).astype(int)
    vals, counts = np.unique(n_bins_gap, return_counts=True)
    mode_n_bins_gap = int(vals[np.argmax(counts)])

    valid_row_idx = np.where(n_bins_gap == mode_n_bins_gap)[0]
    if len(valid_row_idx) < min_valid_trials:
        return None, None, None

    n_bins_pre = int(round(pre_pad / bin_width))
    n_bins_total = n_bins_pre + mode_n_bins_gap

    tensor = np.zeros((len(unit_ids), len(valid_row_idx), n_bins_total), dtype=np.uint8)
    for u_i, uid in enumerate(unit_ids):
        st = np.sort(np.asarray(spike_times_dict.get(uid, np.array([])), dtype=np.float64))
        for t_i, row_i in enumerate(valid_row_idx):
            t0 = starts[row_i] - pre_pad
            t1 = t0 + n_bins_total * bin_width
            sel = st[(st >= t0) & (st < t1)]
            bin_idx = np.floor((sel - t0) / bin_width).astype(int)
            bin_idx = bin_idx[(bin_idx >= 0) & (bin_idx < n_bins_total)]
            tensor[u_i, t_i, bin_idx] = 1

    window_duration_sec = n_bins_total * bin_width
    return tensor, valid_row_idx, window_duration_sec


# ============================================================
# 窗口化指数滤波
# ============================================================
def windowed_exponential_smooth(traces, window_ms=SMOOTH_WINDOW_MS, tau_ms=SMOOTH_TAU_MS, dt_ms=1):
    """
    造了一个长度为10个bin(=10ms)的"权重条"，idx=0(当前这一刻)权重最大，
    越往前(历史)权重按exp(-t/20ms)指数衰减，10ms之后的历史直接截断
    """
    n_kernel = max(1, int(round(window_ms / dt_ms)))
    idx = np.arange(n_kernel)
    kernel = np.exp(-idx * dt_ms / tau_ms)
    kernel = kernel / kernel.sum()

    def _causal_convolve_1d(x):
        x_padded = np.concatenate([np.zeros(n_kernel - 1), x])
        return np.convolve(x_padded, kernel, mode="valid")

    return np.apply_along_axis(_causal_convolve_1d, -1, traces)


# ============================================================
# 从一个bool mask里固定抽样到n_trials_fixed个
# ============================================================
def subsample_mask(mask, n=N_TRIALS_FIXED, random_state=RANDOM_STATE_FIGURE):
    """从满足条件的trial池里(可能有几百个)，随机固定抽n个，
    对应图注里的'averaged across 50 trials'。不够n个就全部保留并提醒。
    """
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return mask
    if len(idx) <= n:
        print(f"    [提醒] 该条件下只有{len(idx)}个trial，少于要求的{n}个，全部使用")
        return mask
    rng = np.random.default_rng(random_state)
    keep = rng.choice(idx, size=n, replace=False)
    new_mask = np.zeros_like(mask)
    new_mask[keep] = True
    return new_mask


# ============================================================
# 平均 + 固定抽样 + 平滑 + 峰值归一化 + 降序排序，一次做完
# ============================================================
def get_avg_order(tensor, trial_selector_mask, n_trials_fixed=N_TRIALS_FIXED,
                   random_state=RANDOM_STATE_FIGURE,
                   smooth_window_ms=SMOOTH_WINDOW_MS, smooth_tau_ms=SMOOTH_TAU_MS, dt_ms=1):
    """
    输入是"整个session的大矩阵tensor" + "一个bool数组trial_selector_mask(标出这次要看哪个条件的flash)"
    输出是"这个条件下、排好序、可以直接喂给imshow画热图的矩阵
    """
    if tensor is None or trial_selector_mask.sum() == 0:
        return None, None, 0

    mask = subsample_mask(trial_selector_mask, n=n_trials_fixed, random_state=random_state)
    n_used = int(mask.sum())

    sp_avg = tensor[:, mask, :].mean(axis=1)
    sp_avg = windowed_exponential_smooth(sp_avg, window_ms=smooth_window_ms,
                                          tau_ms=smooth_tau_ms, dt_ms=dt_ms)
    sp_avg = sp_avg / (sp_avg.max(axis=1, keepdims=True) + 1e-6)

    ind = np.argmax(sp_avg, axis=1)
    order = np.argsort(ind)[::-1]   # 降序，跟老师现有脚本一致
    return sp_avg, order, n_used


# ============================================================
# change vs no-change的trial数平衡
# ============================================================
def balance_masks(mask_a, mask_b, random_state=RANDOM_STATE_FIGURE):
    """
    no-change 比 change数量多很多，
    这里使两组数量相等（等于原来较少那组的数量)，然后这两组各自再交给subsample_mask进一步抽到50个
    """
    mask_a, mask_b = mask_a.copy(), mask_b.copy()
    n_a, n_b = int(mask_a.sum()), int(mask_b.sum())
    n_min = min(n_a, n_b)
    rng = np.random.default_rng(random_state)
    for mask, n in [(mask_a, n_a), (mask_b, n_b)]:
        if n > n_min:
            true_idx = np.where(mask)[0]
            remove_idx = rng.choice(true_idx, size=n - n_min, replace=False)
            mask[remove_idx] = False
    return mask_a, mask_b


# ============================================================
# B/C行分组：当前图像身份 / 前一张图像身份
# ============================================================
def get_current_and_preceding_masks(trials_subset, valid_row_idx):
    """
    从这个session全部有效flash里，挑出"当前图是img1"、"当前图是img2"、
    "前一张图是img1"、"前一张图是img2"这4组flash各自对应的bool mask。
    """
    image_names = trials_subset["image_name"].values[valid_row_idx]
    pre_image_names = np.concatenate([["nothing"], image_names[:-1]])

    unique_imgs = np.unique(image_names)
    img1, img2 = (unique_imgs.tolist() + [None, None])[:2]

    def _mask(arr, val):
        if val is None:
            return np.zeros(len(arr), dtype=bool)
        return arr == val

    return dict(
        img1=img1, img2=img2,
        mask_cur_img1=_mask(image_names, img1),
        mask_cur_img2=_mask(image_names, img2),
        mask_pre_img1=_mask(pre_image_names, img1),
        mask_pre_img2=_mask(pre_image_names, img2),
    )


# ============================================================
# 画图
# ============================================================
def plot_condition_panel(ax, sp_avg, order=None, title="", show_xlabel=True,
                          window=(-PRE_PAD_SEC, 0.7),
                          stim_duration=STIM_DURATION_SEC, response_window=RESPONSE_WINDOW_SEC):
    if sp_avg is None or sp_avg.size == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([]); ax.set_yticks([])
        return None, order
    if order is None:
        ind = np.argmax(sp_avg, axis=1)
        order = np.argsort(ind)[::-1]

    n_time = sp_avg.shape[1]
    bin_width = (window[1] - window[0]) / n_time

    def t_to_bin(t):
        return (t - window[0]) / bin_width

    im = ax.imshow(sp_avg[order], aspect="auto", cmap="Blues")

    stim_end = min(stim_duration, window[1])
    if stim_end > 0:
        ax.axvspan(t_to_bin(0), t_to_bin(stim_end), color="gray", alpha=0.25, lw=0)

    if response_window is not None:
        r0, r1 = response_window
        r0, r1 = max(r0, window[0]), min(r1, window[1])
        if r1 > r0:
            ax.axvspan(t_to_bin(r0), t_to_bin(r1), color="black", alpha=0.15, lw=0)

    ax.set_xticks([0, n_time // 2, n_time - 1])
    ax.set_xticklabels([f"{window[0]*1000:.0f}", f"{(window[0]+window[1])/2*1000:.0f}",
                         f"{window[1]*1000:.0f}"])
    if show_xlabel:
        ax.set_xlabel("Time from image onset (ms)")
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)
    return im, order


# ============================================================
# 主函数：生成单个session的condition-dependent spike-order图
# ============================================================
def make_condition_dependent_figure(session_id, unit_master, random_state=RANDOM_STATE_FIGURE,
                                     structures="VISp"):
    data = get_session_structure_data(session_id, unit_master, structures=structures)
    if data is None:
        print(f"session {session_id} [{structures}]: 数据不全，跳过画图")
        return None

    unit_ids, trials = data["unit_ids"], data["trials"]
    spike_times = data["spike_times"]

    if "stimulus_block" in trials.columns:
        trials = trials[trials["stimulus_block"] == 0].sort_values("start_time").reset_index(drop=True)
    elif "active" in trials.columns and trials["active"].notna().any():
        trials = trials[trials["active"].fillna(True)].sort_values("start_time").reset_index(drop=True)

    tensor, valid_row_idx, window_dur = build_variable_length_tensor(spike_times, unit_ids, trials)
    if tensor is None:
        print(f"session {session_id} [{structures}]: 有效trial数不足，跳过画图")
        return None
    window = (-PRE_PAD_SEC, window_dur - PRE_PAD_SEC)

    is_change_valid = trials["is_change"].astype(bool).values[valid_row_idx]

    # ---- A行 ----
    mask_change, mask_nochange = balance_masks(is_change_valid, ~is_change_valid, random_state=random_state)
    sp_change, order_a, n_change = get_avg_order(tensor, mask_change, random_state=random_state)
    sp_nochange, _, n_nochange = get_avg_order(tensor, mask_nochange, random_state=random_state)

    # ---- B/C行 ----
    bc = get_current_and_preceding_masks(trials, valid_row_idx)
    sp_cur1, order_b, n_cur1 = get_avg_order(tensor, bc["mask_cur_img1"], random_state=random_state)
    sp_cur2, _, n_cur2 = get_avg_order(tensor, bc["mask_cur_img2"], random_state=random_state)
    sp_pre1, order_c, n_pre1 = get_avg_order(tensor, bc["mask_pre_img1"], random_state=random_state)
    sp_pre2, _, n_pre2 = get_avg_order(tensor, bc["mask_pre_img2"], random_state=random_state)

    fig, axes = plt.subplots(3, 3, figsize=(12, 10))

    plot_condition_panel(axes[0, 0], sp_change, order=order_a, title="Condition 1\n(change)", window=window)
    plot_condition_panel(axes[0, 1], sp_nochange, order=order_a, title="same order as left", window=window)
    plot_condition_panel(axes[0, 2], sp_nochange, title="Condition 2\n(no-change), own order", window=window)
    axes[0, 0].set_ylabel(f"A: change / no-change\n(n={n_change}/{n_nochange})", fontsize=9)

    img1, img2 = bc["img1"], bc["img2"]
    plot_condition_panel(axes[1, 0], sp_cur1, order=order_b, title=f"Condition 1\n(image {img1})", window=window)
    plot_condition_panel(axes[1, 1], sp_cur2, order=order_b, title="same order as left", window=window)
    plot_condition_panel(axes[1, 2], sp_cur2, title=f"Condition 2\n(image {img2}), own order", window=window)
    axes[1, 0].set_ylabel(f"B: current image identity\n(n={n_cur1}/{n_cur2})", fontsize=9)

    plot_condition_panel(axes[2, 0], sp_pre1, order=order_c, title=f"Condition 1\n(prev {img1})", window=window)
    plot_condition_panel(axes[2, 1], sp_pre2, order=order_c, title="same order as left", window=window)
    plot_condition_panel(axes[2, 2], sp_pre2, title=f"Condition 2\n(prev {img2}), own order", window=window)
    axes[2, 0].set_ylabel(f"C: preceding image identity\n(n={n_pre1}/{n_pre2})", fontsize=9)

    # 脑区标签用于标题/文件名，避免不同脑区的图互相覆盖
    structure_label = structures if isinstance(structures, str) else "+".join(structures)

    fig.suptitle(f"Session {session_id} — condition-dependent spike-order "
                 f"({structure_label}, n={len(unit_ids)} units, "
                 f"smoothed {SMOOTH_WINDOW_MS}/{SMOOTH_TAU_MS}ms)")
    fig.tight_layout()

    save_path = FIGURE_DIR / f"{session_id}_{structure_label}_condition_dependent_order.png"
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"  已保存: {save_path}  "
          f"(A行n={n_change}/{n_nochange}, B行n={n_cur1}/{n_cur2}, C行n={n_pre1}/{n_pre2})")
    return fig





# ============================================================
# 驱动循环：只跑V1(VISp)。make_condition_dependent_figure本身支持任意
# structures参数，想扩展到别的脑区，在下面调用时改掉即可。
# 图按session单独存一张，已存在的直接跳过，不重新算。
# ============================================================
# 2026-10-07 起停用（用户决定）：每session一张的spike-order热图不看了，
# 省时间也省得在figures/里堆97张图。量化结论由下面的Report第2部分
# (rank-order dissimilarity汇总表)承载。想恢复就把下面这段取消注释。
# for sid in session_manifest["ecephys_session_id"]:
#     save_path = FIGURE_DIR / f"{sid}_VISp_condition_dependent_order.png"
#     if save_path.exists():
#         print(f"  [跳过] {save_path.name} 已存在，跳到下一个session")
#         continue
#     make_condition_dependent_figure(sid, unit_master, structures="VISp")




# ============================================================
# Report第2部分：Rank-order dissimilarity 跨条件统计 (复现Chen 2026 Fig.6A-C)
# ============================================================

"""
我们将时间编码灵活性量化为 排序差异性，D = 1 − ρ，
其中ρ是两种条件下峰值潜伏期顺序之间的 Spearman 等级相关系数。
D 值越大，表明时间顺序对条件的依赖性越强。
"""

def compute_rank_dissimilarity_for_session(session_id, unit_master, window=(-0.05, 0.3)):
    data = get_session_v1_data(session_id, unit_master)
    if data is None:
        return None
    unit_ids, trials, spike_times = data["unit_ids"], data["trials"], data["spike_times"]

    if "active" in trials.columns and trials["active"].notna().any():
        trials = trials[trials["active"].fillna(True)]

    is_change = trials["is_change"].astype(bool)
    result = dict(ecephys_session_id=session_id, n_units=len(unit_ids))

    t_change = trials.loc[is_change, "start_time"].values
    t_nochange = trials.loc[~is_change, "start_time"].values
    tr_c = condition_trace(spike_times, unit_ids, t_change, window)
    tr_nc = condition_trace(spike_times, unit_ids, t_nochange, window)
    result["D_change_nochange"] = rank_order_dissimilarity(tr_c, tr_nc) if (tr_c is not None and tr_nc is not None) else np.nan

    img_counts = trials.loc[is_change, "image_name"].value_counts()
    if len(img_counts) >= 2:
        img1, img2 = img_counts.index[:2]
        t1 = trials.loc[is_change & (trials["image_name"] == img1), "start_time"].values
        t2 = trials.loc[is_change & (trials["image_name"] == img2), "start_time"].values
        tr1, tr2 = condition_trace(spike_times, unit_ids, t1, window), condition_trace(spike_times, unit_ids, t2, window)
        result["D_current_image"] = rank_order_dissimilarity(tr1, tr2) if (tr1 is not None and tr2 is not None) else np.nan
    else:
        result["D_current_image"] = np.nan

    if "previous_image_name" in trials.columns:
        pre_counts = trials.loc[is_change, "previous_image_name"].value_counts()
        if len(pre_counts) >= 2:
            pre1, pre2 = pre_counts.index[:2]
            t1 = trials.loc[is_change & (trials["previous_image_name"] == pre1), "start_time"].values
            t2 = trials.loc[is_change & (trials["previous_image_name"] == pre2), "start_time"].values
            tr1, tr2 = condition_trace(spike_times, unit_ids, t1, window), condition_trace(spike_times, unit_ids, t2, window)
            result["D_preceding_image"] = rank_order_dissimilarity(tr1, tr2) if (tr1 is not None and tr2 is not None) else np.nan
        else:
            result["D_preceding_image"] = np.nan
    else:
        result["D_preceding_image"] = np.nan

    return result


def summarize_rank_dissimilarity(unit_master, session_manifest, window=(-0.05, 0.3)):
    rows = []
    for session_id in session_manifest["ecephys_session_id"]:
        r = compute_rank_dissimilarity_for_session(session_id, unit_master, window)
        if r is not None:
            rows.append(r)
    df = pd.DataFrame(rows)
    df = df.merge(
        session_manifest[["ecephys_session_id", "experience_level", "mouse_id"]],
        on="ecephys_session_id", how="left",
    )
    df.to_csv(OUTPUT_DIR / "rank_dissimilarity_summary.csv", index=False)
    return df


def plot_rank_dissimilarity_bar(df):
    metrics = ["D_change_nochange", "D_current_image", "D_preceding_image"]
    labels = ["change/no-change", "current image", "preceding image"]

    fig, ax = plt.subplots(figsize=(7, 5))
    groups = df["experience_level"].dropna().unique()
    width = 0.8 / max(len(groups), 1)

    for gi, group in enumerate(groups):
        sub = df[df["experience_level"] == group]
        means = [sub[m].mean() for m in metrics]
        sems = [sub[m].std(ddof=1) / np.sqrt(max(sub[m].notna().sum(), 1)) for m in metrics]
        x = np.arange(len(metrics)) + gi * width
        ax.bar(x, means, width=width, yerr=sems, capsize=3, label=str(group))

    ax.set_xticks(np.arange(len(metrics)) + width * (len(groups) - 1) / 2)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Rank-order dissimilarity D = 1 - ρ")
    ax.set_title("Condition-dependence of peak-latency order (V1)\n(higher = more condition information)")
    ax.legend(title="experience_level")
    fig.tight_layout()
    save_path = FIGURE_DIR / "rank_dissimilarity_summary.png"
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"已保存: {save_path}")
    return fig





# 这个分析只产出一份汇总csv+一张图(不按session分开存)，跳过判断也是按
# "整个分析"这个粒度：csv和图都已存在就直接读现成的，不重新算。
_rank_diss_csv = OUTPUT_DIR / "rank_dissimilarity_summary.csv"
_rank_diss_png = FIGURE_DIR / "rank_dissimilarity_summary.png"
if _rank_diss_csv.exists() and _rank_diss_png.exists():
    print(f"  [跳过] {_rank_diss_csv.name} 和对应的图都已存在，直接读取现成结果，"
          f"跳到下一个analysis（想强制重算，先手动删除这个csv或图）")
    d_summary = pd.read_csv(_rank_diss_csv)
else:
    d_summary = summarize_rank_dissimilarity(unit_master, session_manifest)
    plot_rank_dissimilarity_bar(d_summary)
print(d_summary)




# ============================================================
# (辅助) evoked sparseness计算函数 —— 第5部分要用到
# ============================================================

def compute_sparseness_for_session(session_id, unit_master, stim_window=(0.0, 0.25)):
    data = get_session_v1_data(session_id, unit_master)
    if data is None:
        return None
    unit_ids, trials, spike_times = data["unit_ids"], data["trials"], data["spike_times"]

    if "active" in trials.columns and trials["active"].notna().any():
        trials = trials[trials["active"].fillna(True)]
    is_change = trials["is_change"].astype(bool)
    change_trials = trials[is_change]

    images = change_trials["image_name"].dropna().unique()
    if len(images) < 2:
        return None

    responses = np.zeros((len(images), len(unit_ids)))
    for i, img in enumerate(images):
        t_starts = change_trials.loc[change_trials["image_name"] == img, "start_time"].values
        if len(t_starts) == 0:
            continue
        tensor = bin_spikes_population(spike_times, unit_ids, t_starts, window=stim_window, bin_width=0.001)
        responses[i] = tensor.mean(axis=1).sum(axis=1)

    life_sp = lifetime_sparseness(responses)
    pop_sp = population_sparseness(responses)
    return dict(
        ecephys_session_id=session_id,
        n_units=len(unit_ids),
        n_images=len(images),
        lifetime_sparseness_mean=np.nanmean(life_sp),
        population_sparseness_mean=np.nanmean(pop_sp),
    )


def summarize_sparseness(unit_master, session_manifest):
    rows = [compute_sparseness_for_session(sid, unit_master) for sid in session_manifest["ecephys_session_id"]]
    df = pd.DataFrame([r for r in rows if r is not None])
    df = df.merge(
        session_manifest[["ecephys_session_id", "experience_level", "mouse_id"]],
        on="ecephys_session_id", how="left",
    )
    df.to_csv(OUTPUT_DIR / "sparseness_summary.csv", index=False)
    return df




# ============================================================
# Report第3部分：Spontaneous Population Firing Rate, Familiar vs Novel
# ============================================================

def compute_spontaneous_rate_for_session(session_id, unit_master):
    """
    "这一段窗口内，V1里每个神经元各自的发放率"（population_firing_rates_in_window
    返回的是一个数组，长度=神经元数），然后对这些神经元取一次平均（np.nanmean(r)），
    得到"这一段窗口的群体平均发放率"这一个数字。如果有多段合格窗口，每段窗口各自先算出一个数字，再平均。
    """
    data = get_session_v1_data(session_id, unit_master)
    if data is None or data["epochs"] is None:
        return None
    spont_windows = get_spontaneous_windows(data["epochs"]) ## block 3 in the experiment
    if len(spont_windows) == 0:
        return None

    rates = []
    for _, w in spont_windows.iterrows():
        r = population_firing_rates_in_window(
            data["spike_times"], data["unit_ids"], w["start_time"], w["end_time"]
        )
        rates.append(np.nanmean(r))

    return dict(
        ecephys_session_id=session_id,
        n_units=len(data["unit_ids"]),
        n_spont_epochs=len(spont_windows),
        spontaneous_rate_mean=np.nanmean(rates),
    )


def summarize_spontaneous_rate(unit_master, session_manifest):
    rows = [compute_spontaneous_rate_for_session(sid, unit_master) for sid in session_manifest["ecephys_session_id"]]
    df = pd.DataFrame([r for r in rows if r is not None])
    df = df.merge(
        session_manifest[["ecephys_session_id", "experience_level", "mouse_id"]],
        on="ecephys_session_id", how="left",
    )
    df.to_csv(OUTPUT_DIR / "spontaneous_rate_summary.csv", index=False)
    return df


def plot_familiar_vs_novel(df, value_col, ylabel, title):
    fig, ax = plt.subplots(figsize=(4, 5))
    groups = ["Familiar", "Novel"]
    means = [df.loc[df.experience_level == g, value_col].mean() for g in groups]
    sems = [
        df.loc[df.experience_level == g, value_col].std(ddof=1)
        / np.sqrt(max((df.experience_level == g).sum(), 1))
        for g in groups
    ]
    ax.bar(groups, means, yerr=sems, capsize=4, color=["#4C72B0", "#DD8452"])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    save_path = FIGURE_DIR / f"{value_col}_familiar_vs_novel.png"
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"已保存: {save_path}")
    return fig





# 同样按"整个分析"粒度判断跳过
_spont_csv = OUTPUT_DIR / "spontaneous_rate_summary.csv"
_spont_png = FIGURE_DIR / "spontaneous_rate_mean_familiar_vs_novel.png"
if _spont_csv.exists() and _spont_png.exists():
    print(f"  [跳过] {_spont_csv.name} 和对应的图都已存在，直接读取现成结果，跳到下一个analysis")
    spont_summary = pd.read_csv(_spont_csv)
else:
    spont_summary = summarize_spontaneous_rate(unit_master, session_manifest)
    if spont_summary["experience_level"].nunique() >= 2:
        plot_familiar_vs_novel(
            spont_summary, "spontaneous_rate_mean",
            "Spontaneous population firing rate (Hz)",
            "V1 spontaneous activity: Familiar vs Novel",
        )
print(spont_summary)




# ============================================================
# Report第4部分：Spontaneous vs Evoked correlation 结构对比
# ============================================================

CORR_FIGURE_DIR = OUTPUT_DIR / "figures" / "correlation_structure"
CORR_FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def analyze_session_correlation_structure(session_id, unit_master, evoked_bin_width=0.1,
                                           spont_bin_width=0.1, make_plot=True):
    """
    选取block 0（evoked activity）和 block 3（spontanous），计算各自的corr矩阵
    再计算两个矩阵之间的corr
    """
    data = get_session_v1_data(session_id, unit_master)
    if data is None or data["epochs"] is None:
        print(f"session {session_id}: 数据不全，跳过")
        return None

    unit_ids, spike_times, epochs = data["unit_ids"], data["spike_times"], data["epochs"]

    active_rows = epochs[epochs["block_type"] == "active_change_detection"]
    if len(active_rows) == 0:
        print(f"session {session_id}: 没找到active_change_detection block，跳过")
        return None
    evoked_start, evoked_end = active_rows.iloc[0][["start_time", "end_time"]]

    spont_windows = get_spontaneous_windows(epochs)
    if len(spont_windows) == 0:
        print(f"session {session_id}: 没有足够长的spontaneous期，跳过")
        return None
    longest = spont_windows.loc[spont_windows["duration"].idxmax()]
    spont_start, spont_end = longest["start_time"], longest["end_time"]

    mat_evoked = compute_binned_matrix(spike_times, unit_ids, evoked_start, evoked_end, evoked_bin_width)
    mat_spont = compute_binned_matrix(spike_times, unit_ids, spont_start, spont_end, spont_bin_width)
    if mat_evoked is None or mat_spont is None:
        print(f"session {session_id}: bin数量不足，跳过")
        return None

    corr_evoked = pairwise_correlation_matrix(mat_evoked)
    corr_spont = pairwise_correlation_matrix(mat_spont)
    r, p, va, vb = compare_correlation_structures(corr_evoked, corr_spont)

    if make_plot:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        im0 = axes[0].imshow(corr_evoked, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
        axes[0].set_title(f"Evoked correlation matrix\n(n={len(unit_ids)} units, "
                           f"{mat_evoked.shape[1]} bins @ {evoked_bin_width*1000:.0f}ms)")
        fig.colorbar(im0, ax=axes[0], fraction=0.046)

        im1 = axes[1].imshow(corr_spont, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
        axes[1].set_title(f"Spontaneous correlation matrix\n"
                           f"({mat_spont.shape[1]} bins @ {spont_bin_width*1000:.0f}ms, "
                           f"duration={spont_end-spont_start:.0f}s)")
        fig.colorbar(im1, ax=axes[1], fraction=0.046)

        axes[2].scatter(va, vb, s=4, alpha=0.3)
        lims = [min(va.min(), vb.min()), max(va.max(), vb.max())]
        axes[2].plot(lims, lims, "k--", linewidth=1)
        axes[2].set_xlabel("Evoked pairwise correlation")
        axes[2].set_ylabel("Spontaneous pairwise correlation")
        axes[2].set_title(f"Structure similarity: r={r:.3f} (p={p:.2e})")

        fig.suptitle(f"Session {session_id} — spontaneous vs evoked correlation structure")
        fig.tight_layout()
        save_path = CORR_FIGURE_DIR / f"{session_id}_corr_structure.png"
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.show()
        print(f"  已保存: {save_path}")

    return dict(
        ecephys_session_id=session_id,
        n_units=len(unit_ids),
        n_bins_evoked=mat_evoked.shape[1],
        n_bins_spont=mat_spont.shape[1],
        spont_duration_s=spont_end - spont_start,
        structure_similarity_r=r,
        structure_similarity_p=p,
        mean_corr_evoked=np.nanmean(va),
        mean_corr_spont=np.nanmean(vb),
    )


def summarize_correlation_structure(unit_master, session_manifest):
    rows = []
    for sid in session_manifest["ecephys_session_id"]:
        r = analyze_session_correlation_structure(sid, unit_master)
        if r is not None:
            rows.append(r)
    df = pd.DataFrame(rows)
    df = df.merge(
        session_manifest[["ecephys_session_id", "experience_level", "mouse_id"]],
        on="ecephys_session_id", how="left",
    )
    df.to_csv(OUTPUT_DIR / "correlation_structure_summary.csv", index=False)
    return df


def plot_structure_similarity_summary(df):
    fig, ax = plt.subplots(figsize=(5, 5))
    colors = df["experience_level"].map({"Familiar": "#4C72B0", "Novel": "#DD8452"})
    ax.bar(range(len(df)), df["structure_similarity_r"], color=colors)
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["ecephys_session_id"], rotation=45, ha="right")
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_ylabel("Structure similarity r\n(evoked vs spontaneous pairwise corr)")
    ax.set_title("Does spontaneous activity 'replay' evoked correlation structure?")
    fig.tight_layout()
    save_path = CORR_FIGURE_DIR / "structure_similarity_summary.png"
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"已保存: {save_path}")
    return fig





# 按"整个分析"粒度判断跳过。这个分析还会给每个session单独存一张相关矩阵图
# (在summarize_correlation_structure内部循环里)，但跳过判断只看最终汇总
# csv+汇总图在不在——只是某几个session的单独图丢了不会被发现，想强制重算
# 就手动删掉汇总csv或汇总图。
_corr_csv = OUTPUT_DIR / "correlation_structure_summary.csv"
_corr_png = CORR_FIGURE_DIR / "structure_similarity_summary.png"
if _corr_csv.exists() and _corr_png.exists():
    print(f"  [跳过] {_corr_csv.name} 和汇总图都已存在，直接读取现成结果，跳到下一个analysis")
    corr_summary = pd.read_csv(_corr_csv)
else:
    corr_summary = summarize_correlation_structure(unit_master, session_manifest)
    if len(corr_summary) > 0:
        plot_structure_similarity_summary(corr_summary)
print(corr_summary)




# ============================================================
# Report第5部分：Spontaneous vs Evoked Sparseness对比 (不含Poisson null检验，按要求删除)
# ============================================================

SPARSE_FIGURE_DIR = OUTPUT_DIR / "figures" / "sparseness_comparison"
SPARSE_FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def make_pseudo_trial_windows(start, end, window_duration=0.25):
    """
    制造假的250ms spontanous 窗口
    """
    n_windows = int(np.floor((end - start) / window_duration))
    return [(start + i * window_duration, start + (i + 1) * window_duration)
            for i in range(n_windows)]


def count_spikes_in_windows(spike_times_dict, unit_ids, windows):
    """
    对每个神经元、每个250ms小窗口，数这个窗口里有几个spike。
    最后得到responses矩阵，形状是(n_fake_trial, n_neuron)；
    evoked的response就是（8，n_neuron)
    """
    mat = np.zeros((len(windows), len(unit_ids)))
    for j, uid in enumerate(unit_ids):
        st = spike_times_dict.get(uid, np.array([]))
        for i, (w0, w1) in enumerate(windows):
            mat[i, j] = np.sum((st >= w0) & (st < w1))
    return mat


def compute_spontaneous_sparseness(session_id, unit_master, window_duration=0.25):
    """
    挑选最长的block 3来算
    """
    data = get_session_v1_data(session_id, unit_master)
    if data is None or data["epochs"] is None:
        return None
    unit_ids, spike_times, epochs = data["unit_ids"], data["spike_times"], data["epochs"]

    spont_windows_df = get_spontaneous_windows(epochs)
    if len(spont_windows_df) == 0:
        return None
    longest = spont_windows_df.loc[spont_windows_df["duration"].idxmax()]
    pseudo_windows = make_pseudo_trial_windows(longest["start_time"], longest["end_time"], window_duration)
    if len(pseudo_windows) < 2:
        return None

    responses = count_spikes_in_windows(spike_times, unit_ids, pseudo_windows)
    return dict(
        n_conditions=len(pseudo_windows),
        lifetime_sparseness_mean=np.nanmean(lifetime_sparseness(responses)),
        population_sparseness_mean=np.nanmean(population_sparseness(responses)),
    )


def compare_sparseness_for_session(session_id, unit_master, window_duration=0.25):
    """
    evoked和spontanous放在一起比较
    """
    evoked_r = compute_sparseness_for_session(session_id, unit_master)
    spont_r = compute_spontaneous_sparseness(session_id, unit_master, window_duration)
    if evoked_r is None or spont_r is None:
        print(f"session {session_id}: evoked或spontaneous sparseness算不出来，跳过")
        return None
    return dict(
        ecephys_session_id=session_id,
        evoked_n_conditions=evoked_r["n_images"],
        evoked_lifetime_sparseness=evoked_r["lifetime_sparseness_mean"],
        evoked_population_sparseness=evoked_r["population_sparseness_mean"],
        spont_n_conditions=spont_r["n_conditions"],
        spont_lifetime_sparseness=spont_r["lifetime_sparseness_mean"],
        spont_population_sparseness=spont_r["population_sparseness_mean"],
    )


def summarize_sparseness_comparison(unit_master, session_manifest, window_duration=0.25):
    rows = []
    for sid in session_manifest["ecephys_session_id"]:
        r = compare_sparseness_for_session(sid, unit_master, window_duration)
        if r is not None:
            rows.append(r)
    df = pd.DataFrame(rows)
    df = df.merge(
        session_manifest[["ecephys_session_id", "experience_level", "mouse_id"]],
        on="ecephys_session_id", how="left",
    )
    df.to_csv(OUTPUT_DIR / "sparseness_comparison_summary.csv", index=False)
    return df


def plot_sparseness_comparison(df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    metrics = [("lifetime_sparseness", "Lifetime sparseness"),
               ("population_sparseness", "Population sparseness")]
    for ax, (metric, label) in zip(axes, metrics):
        x = np.arange(len(df))
        width = 0.35
        ax.bar(x - width / 2, df[f"evoked_{metric}"], width, label="Evoked", color="#4C72B0")
        ax.bar(x + width / 2, df[f"spont_{metric}"], width, label="Spontaneous", color="#DD8452")
        ax.set_xticks(x)
        ax.set_xticklabels(df["ecephys_session_id"], rotation=45, ha="right")
        ax.set_ylabel(label)
        ax.set_title(f"{label}: evoked vs spontaneous")
        ax.legend()
    fig.tight_layout()
    save_path = SPARSE_FIGURE_DIR / "sparseness_comparison.png"
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"已保存: {save_path}")
    return fig





# 按"整个分析"粒度判断跳过
_sparse_csv = OUTPUT_DIR / "sparseness_comparison_summary.csv"
_sparse_png = SPARSE_FIGURE_DIR / "sparseness_comparison.png"
if _sparse_csv.exists() and _sparse_png.exists():
    print(f"  [跳过] {_sparse_csv.name} 和图都已存在，直接读取现成结果，跳到下一个analysis")
    sparse_cmp_summary = pd.read_csv(_sparse_csv)
else:
    sparse_cmp_summary = summarize_sparseness_comparison(unit_master, session_manifest)
    if len(sparse_cmp_summary) > 0:
        plot_sparseness_comparison(sparse_cmp_summary)
print(sparse_cmp_summary)

# ============================================================
# TEST 1: 外推残差解码 + TEST 2: change vs no-change残差效应对比
# ============================================================
#
# 在真实的change-detection trial上（不借助omission作为代理），检验：
# VISp神经元60-100ms的"第二波"活动，除了对20-60ms前馈信号的线性外推，
# 是否还携带额外信息（当前图像身份/change-vs-no-change/发放顺序）？
#
# TEST 1 — 外推残差解码（Extrapolation-residual decoding）
#     对每个VISp神经元，用交叉验证的岭回归，只根据trial间20-60ms窗口的
#     关系学习"如果60-100ms只是前馈信号的延续/衰减，应该长什么样"的
#     样本外预测（这是"纯前馈延续"的null假设）。然后比较用
#     (a) 早窗口特征 (b) 实际晚窗口特征 (c) 外推的晚窗口特征(null)
#     (d) 残差=实际-外推 分别解码图像身份/change-vs-no-change的准确率。
#     如果残差在permutation检验下显著高于chance，说明60-100ms存在无法
#     用前馈延续解释的额外信息。
#
# TEST 2 — change vs no-change的残差效应对比
#     Test 1的直接后续：把flash按"跟上一张flash相比图像是否变化"分成
#     change/no-change两组，各自独立重跑一遍Test 1的残差解码流程，成对
#     比较两组的效应量。change效应明显大于no-change，则支持"额外信息
#     specifically跟随局部预测违背"（预测编码账户）；两组相近，则更像是
#     每次flash都会发生的常规recurrent sharpening。
#
# 两部分都用session级别的配对统计(Wilcoxon signed-rank)。

# ======================================================================
# 数据读取适配器：get_trial_table / get_unit_table / get_spike_times，
# TEST 1-4都用这几个函数取数据。
# ======================================================================

def get_trial_table(session_id):
    """
    读取缓存的增强trial表(每行是一次flash/stimulus presentation)，标准化成
    本脚本需要的列：

      - 只保留active change-detection block的flash('active'==True)，
        排除passive replay / RF mapping / full-field flash / gray-screen。
      - change_time      <- start_time (所有flash的onset时间，不只是change
                             flash，方便比较change vs no-change/repeat)
      - is_change         <- is_change (原表已经是bool)
      - is_omission       <- omitted
      - image_id          <- image_name (这次flash实际显示的图像，不管是
                             change还是repeat)
      - response_latency  <- trial_response_time - start_time (这次flash
                             对应的behavioral trial没有响应就是NaN；同一个
                             behavioral trial的多个flash共享trial_*列，所以
                             只有真正紧邻一次舔水的那次flash latency才会小，
                             其余flash是大值或NaN)
      - trial_type        <- 由trial_hit/trial_miss/trial_false_alarm/
                             trial_correct_reject推导，供可选的混淆变量筛选
    """
    cache_data = load_session_cache(session_id)
    if "trials" not in cache_data:
        raise RuntimeError(
            f"session {session_id} 没有缓存的trial表 "
            f"(期望 {session_id}_trials.csv 在 SESSION_CACHE_DIR 下)。"
            f"这个session的提取pipeline跑完了吗？"
        )
    stim = cache_data["trials"].copy()

    if "active" in stim.columns:
        stim = stim[stim["active"].fillna(False).astype(bool)].copy()

    stim["is_change"] = stim["is_change"].fillna(False).astype(bool)
    stim["is_omission"] = (
        stim["omitted"].fillna(False).astype(bool) if "omitted" in stim.columns
        else pd.Series(False, index=stim.index)
    )
    stim["change_time"] = stim["start_time"]
    stim["image_id"] = stim["image_name"]

    if "trial_response_time" in stim.columns:
        stim["response_latency"] = stim["trial_response_time"] - stim["start_time"]
    else:
        stim["response_latency"] = np.nan

    outcome_cols = [("trial_hit", "hit"), ("trial_miss", "miss"),
                     ("trial_false_alarm", "false_alarm"),
                     ("trial_correct_reject", "correct_reject")]
    present = [(c, lab) for c, lab in outcome_cols if c in stim.columns]
    if present:
        trial_type = pd.Series("unknown", index=stim.index)
        for c, lab in present:
            mask = stim[c].fillna(False).astype(bool)
            trial_type = trial_type.where(~mask, lab)
        stim["trial_type"] = trial_type
    else:
        stim["trial_type"] = "unknown"

    return stim


def get_unit_table(session_id, structures):
    """
    Filters the pre-built unit_master_table.csv (all sessions concatenated,
    already quality-filtered by build_unit_table_for_session) to this
    session and these structures. Returns a DataFrame with a 'unit_id'
    column (restored from the index) and both 'structure_acronym' (the
    real column name in your table) and an 'ecephys_structure_acronym'
    alias, so downstream code works regardless of which name it expects.
    """
    structures = _as_structure_list(structures)
    unit_master = _get_unit_master()
    units = unit_master[
        (unit_master["ecephys_session_id"] == session_id)
        & (unit_master["structure_acronym"].isin(structures))
    ].copy()
    units = units.reset_index()  # restores 'unit_id' as a column
    units["ecephys_structure_acronym"] = units["structure_acronym"]
    return units


def get_spike_times(session_id, unit_ids):
    """
    Reads cached raw spike times (unbinned, uncut) for this session and
    returns the {unit_id: spike_times_array} dict this script needs.
    """
    cache_data = load_session_cache(session_id)
    if "spike_times" not in cache_data:
        raise RuntimeError(
            f"No cached spike times found for session {session_id} "
            f"(expected {session_id}_spikes.h5 under SESSION_CACHE_DIR)."
        )
    spikes = cache_data["spike_times"]  # dict {int(unit_id): np.array}
    return {int(uid): spikes.get(int(uid), np.array([])) for uid in unit_ids}


# ======================================================================
# CORE FEATURE EXTRACTION
# ======================================================================

def count_spikes_in_window(spike_times, event_times, window):
    """
    Vectorized-ish spike counting: for each event time, count spikes in
    [event_time + window[0], event_time + window[1]).
    Uses np.searchsorted (O(log n) per trial), same performance fix already
    applied in vbn_fig3_reproduction.py's build_spike_count_features.
    """
    spike_times = np.sort(np.asarray(spike_times))
    counts = np.empty(len(event_times), dtype=float)
    for i, t0 in enumerate(event_times):
        lo = np.searchsorted(spike_times, t0 + window[0], side="left")
        hi = np.searchsorted(spike_times, t0 + window[1], side="left")
        counts[i] = hi - lo
    return counts


def build_session_features(session_id, structures=DEFAULT_STRUCTURES,
                            exclude_confounded=True, verbose=True,
                            early_window=None, late_window=None):
    """
    Returns a dict with:
      'early'   : (n_trials, n_neurons) spike-count matrix, early_window
      'late'    : (n_trials, n_neurons) spike-count matrix, late_window
      'is_change': (n_trials,) bool array
      'image_id': (n_trials,) array of current-image identity labels
      'unit_ids': list of neuron ids, same order as columns above
    时间窗默认取模块级 EARLY_WINDOW/LATE_WINDOW（20-60/60-100ms），
    可用参数覆盖以支持时间链外推（如 60-100→100-140ms）。
    Only uses real (non-omission) flashes. Trials whose response_latency
    falls before the end of late_window are optionally excluded to avoid
    lick/motor contamination of the late window (mirrors the
    get_miss_change_starts precedent from line C).
    """
    if early_window is None:
        early_window = EARLY_WINDOW
    if late_window is None:
        late_window = LATE_WINDOW
    structures = _as_structure_list(structures)
    trials = get_trial_table(session_id)
    trials = trials[~trials["is_omission"]].copy()

    if exclude_confounded:
        # Exclude trials where a response occurred before late_window closes,
        # so late-window activity cannot reflect licking/reward-related signals.
        too_early_response = trials["response_latency"] < late_window[1]
        trials = trials[~too_early_response.fillna(False)]

    if len(trials) < 20:
        if verbose:
            print(f"  [{session_id}] too few usable trials ({len(trials)}), skipping")
        return None

    units = get_unit_table(session_id, structures)
    units = units[units["ecephys_structure_acronym"].isin(structures)]
    unit_ids = units["unit_id"].tolist()

    if len(unit_ids) < MIN_NEURONS:
        if verbose:
            print(f"  [{session_id}] too few {structures} neurons ({len(unit_ids)}), skipping")
        return None

    spikes = get_spike_times(session_id, unit_ids)

    event_times = trials["change_time"].values
    early = np.zeros((len(trials), len(unit_ids)))
    late = np.zeros((len(trials), len(unit_ids)))
    for j, uid in enumerate(unit_ids):
        st = spikes.get(uid, np.array([]))
        early[:, j] = count_spikes_in_window(st, event_times, early_window)
        late[:, j] = count_spikes_in_window(st, event_times, late_window)

    return {
        "early": early,
        "late": late,
        "is_change": trials["is_change"].values.astype(bool),
        "is_repeat": (trials["image_name"].values
                      == trials["previous_image_name"].values)
                     if "previous_image_name" in trials.columns
                     else np.zeros(len(trials), dtype=bool),
        "image_id": trials["image_id"].values if "image_id" in trials.columns
                     else trials["image_name"].values,
        "unit_ids": unit_ids,
        "n_trials": len(trials),
    }


# ======================================================================
# TEST 1 — Extrapolation-residual decoding
# ======================================================================

def fit_extrapolation_null(early, late, n_splits=N_SPLITS_EXTRAPOLATE,
                            random_state=RANDOM_STATE):
    """
    Out-of-sample "pure continuation" prediction of the LATE window from the
    EARLY window, learned per neuron via cross-validated ridge regression on
    the trial-to-trial relationship (captures e.g. gain/adaptation scaling
    and any fixed temporal decay/ramp common across trials, WITHOUT letting
    the model see each trial's own late-window value it is predicting).

    Returns predicted_late: (n_trials, n_neurons) array of held-out predictions,
    i.e. the null model's best guess for what 60-100 ms "should" look like if
    it were nothing but a continuation of 20-60 ms.
    """
    n_trials, n_neurons = early.shape
    predicted_late = np.zeros_like(late, dtype=float)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    for j in range(n_neurons):
        x = early[:, j].reshape(-1, 1)
        y = late[:, j]
        preds = np.zeros(n_trials)
        for train_idx, test_idx in kf.split(x):
            if np.std(x[train_idx]) < 1e-8:
                # neuron silent/constant in EARLY window on this fold -> predict train mean
                preds[test_idx] = y[train_idx].mean()
                continue
            model = Ridge(alpha=1.0)
            model.fit(x[train_idx], y[train_idx])
            preds[test_idx] = model.predict(x[test_idx])
        predicted_late[:, j] = np.clip(preds, 0, None)  # spike counts can't be negative

    return predicted_late


def decode_accuracy(features, labels, n_splits=N_SPLITS_DECODE,
                     random_state=RANDOM_STATE):
    """
    Cross-validated multinomial logistic regression decoding accuracy.
    Returns np.nan if any class has too few trials for stratified CV.
    """
    labels = np.asarray(labels)
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2 or counts.min() < n_splits:
        return np.nan

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    accs = []
    for train_idx, test_idx in skf.split(features, labels):
        clf = LogisticRegression(max_iter=2000)
        clf.fit(features[train_idx], labels[train_idx])
        preds = clf.predict(features[test_idx])
        accs.append(accuracy_score(labels[test_idx], preds))
    return float(np.mean(accs))


def residual_permutation_test(residual, labels, observed_acc,
                               n_permutations=N_PERMUTATIONS,
                               n_splits=N_SPLITS_DECODE,
                               random_state=RANDOM_STATE):
    """
    Permutation null for 'does the residual (actual - extrapolated) carry
    decodable information above chance': shuffle labels, redo CV decoding,
    build null distribution, compute p-value for the observed accuracy.
    """
    rng = np.random.default_rng(random_state)
    labels = np.asarray(labels)
    null_accs = np.zeros(n_permutations)
    # 这里是最耗时的地方：每次permutation都要重跑一遍5-fold交叉验证解码，
    # 单个session可能要几分钟，加个进度条(leave=False，跑完自动消失)。
    for p in tqdm(range(n_permutations), desc="  permutation null", leave=False):
        shuffled = rng.permutation(labels)
        null_accs[p] = decode_accuracy(residual, shuffled, n_splits=n_splits,
                                        random_state=random_state + p)
    null_accs = null_accs[~np.isnan(null_accs)]
    if len(null_accs) == 0:
        return np.nan, null_accs
    p_val = (np.sum(null_accs >= observed_acc) + 1) / (len(null_accs) + 1)
    return p_val, null_accs


def run_test1_single_session(feat, decode_target="image_id", verbose=True):
    """
    feat: output of build_session_features()
    decode_target: 'image_id' (current image identity, restricted to change
                   trials where "current image" is unambiguous and well-sampled)
                   or 'is_change' (change vs no-change)

    Returns a dict of decoding accuracies for EARLY / LATE(actual) /
    LATE(extrapolated null) / residual, plus the residual permutation p-value.
    """
    early, late = feat["early"], feat["late"]

    if decode_target == "image_id":
        labels = feat["image_id"]
        # restrict to images with enough trials
        vals, counts = np.unique(labels, return_counts=True)
        keep_vals = vals[counts >= MIN_TRIALS_PER_IMAGE]
        mask = np.isin(labels, keep_vals)
        if mask.sum() < 20 or len(keep_vals) < 2:
            return None
        early, late, labels = early[mask], late[mask], labels[mask]
    else:
        labels = feat["is_change"]

    predicted_late = fit_extrapolation_null(early, late)
    residual = late - predicted_late

    acc_early = decode_accuracy(early, labels)
    acc_late_actual = decode_accuracy(late, labels)
    acc_late_null = decode_accuracy(predicted_late, labels)
    acc_residual = decode_accuracy(residual, labels)

    # PRIMARY statistic: residual decoding accuracy vs its own permutation
    # null. This is the unbiased test -- it asks "after removing whatever
    # 60-100ms activity is predictable from a (smoothed, out-of-sample)
    # continuation of 20-60ms, is there still decodable information left?"
    # NOTE: acc_late_actual vs acc_late_null is kept only as a descriptive
    # reference below, NOT as the significance test -- the extrapolation
    # regression's out-of-sample smoothing can denoise predicted_late
    # relative to the (inherently noisier) real late-window data, which
    # biases a raw accuracy-difference comparison even under the true null.
    p_residual, null_accs = (np.nan, np.array([]))
    residual_effect_vs_chance = np.nan
    if not np.isnan(acc_residual):
        p_residual, null_accs = residual_permutation_test(residual, labels, acc_residual)
        if len(null_accs):
            residual_effect_vs_chance = acc_residual - float(np.mean(null_accs))

    return {
        "n_trials": len(labels),
        "n_classes": len(np.unique(labels)),
        "acc_early": acc_early,
        "acc_late_actual": acc_late_actual,
        "acc_late_extrapolated_null": acc_late_null,
        "acc_residual": acc_residual,
        "p_residual_vs_chance": p_residual,
        "residual_effect_vs_chance": residual_effect_vs_chance,
        "actual_minus_null_DESCRIPTIVE_ONLY": (
            acc_late_actual - acc_late_null
            if not (np.isnan(acc_late_actual) or np.isnan(acc_late_null))
            else np.nan),
    }


def run_test1_all_sessions(sessions=SESSIONS, structures=DEFAULT_STRUCTURES,
                            decode_targets=("image_id", "is_change"),
                            verbose=True):
    """
    Runs Test 1 across all sessions for each decode target, then does the
    session-level paired statistic: Wilcoxon signed-rank of
    residual_effect_vs_chance (residual decoding accuracy minus its own
    permutation-null mean) across sessions against 0. This is the unbiased
    primary statistic -- see run_test1_single_session for why the raw
    acc_late_actual-vs-acc_late_null comparison is kept descriptive-only.
    """
    results = {t: [] for t in decode_targets}
    for session_id in sessions:
        if verbose:
            print(f"[Test 1] session {session_id}")
        feat = build_session_features(session_id, structures, verbose=verbose)
        if feat is None:
            continue
        for target in decode_targets:
            r = run_test1_single_session(feat, decode_target=target, verbose=verbose)
            if r is not None:
                r["session_id"] = session_id
                results[target].append(r)

    summary = {}
    for target, rows in results.items():
        df = pd.DataFrame(rows)
        diffs = df["residual_effect_vs_chance"].dropna().values
        if len(diffs) >= 3:
            stat, p = stats.wilcoxon(diffs)
        else:
            stat, p = np.nan, np.nan
        summary[target] = {
            "per_session": df,
            "median_residual_effect_vs_chance": float(np.median(diffs)) if len(diffs) else np.nan,
            "wilcoxon_stat": stat,
            "wilcoxon_p": p,
            "n_sessions_usable": len(diffs),
        }
    return summary


# ======================================================================
# 自检：用已知真值的合成数据验证Test 1的统计逻辑
# ======================================================================

def _simulate_session(n_trials=200, n_neurons=40, n_images=8,
                       true_effect="none", random_state=0):
    """
    生成有已知真值的合成spike-count数据，独立于真实数据验证上面的统计逻辑。

    true_effect:
      'none'       -> LATE窗口纯粹是EARLY窗口的带噪延续(缩放+噪声)，不含
                       额外的图像/change信息。预期acc_late_actual接近
                       acc_late_null，残差解码结果接近chance。
      'extra_info' -> LATE窗口在延续之外，额外注入一个跟EARLY窗口无关的
                       图像身份信号。预期acc_late_actual > acc_late_null，
                       残差解码显著高于chance。
    """
    rng = np.random.default_rng(random_state)
    image_id = rng.integers(0, n_images, size=n_trials)
    is_change = rng.integers(0, 2, size=n_trials).astype(bool)

    # 每个神经元有一个较弱的图像调谐早窗口均值发放率(故意设成低信噪比，
    # 避免解码准确率封顶到1.0，那样"实际"和"null"就无法区分了)
    early_tuning = rng.gamma(shape=0.6, scale=0.8, size=(n_images, n_neurons))
    early = np.array([rng.poisson(early_tuning[img]) for img in image_id]).astype(float)

    # 纯延续分量：LATE = scale * EARLY + noise
    continuation_scale = rng.uniform(0.4, 0.8, size=n_neurons)
    late = early * continuation_scale + rng.normal(0, 1.2, size=early.shape)

    if true_effect == "extra_info":
        # 注入一个跟EARLY窗口无关的额外图像身份信号，量级跟(较弱的)早窗口调谐相当
        extra_tuning = rng.gamma(shape=0.6, scale=0.8, size=(n_images, n_neurons))
        extra = np.array([rng.poisson(extra_tuning[img]) for img in image_id]).astype(float)
        late = late + extra
        change_boost = rng.normal(0, 1.5, size=n_neurons)
        late = late + np.outer(is_change.astype(float), change_boost)

    late = np.clip(late, 0, None)
    return {
        "early": early,
        "late": late,
        "is_change": is_change,
        "image_id": image_id,
        "unit_ids": [f"sim_{i}" for i in range(n_neurons)],
        "n_trials": n_trials,
    }


def self_check_test1():
    print("=" * 70)
    print("SELF-CHECK — Test 1 (extrapolation-residual decoding)")
    print("=" * 70)
    for effect in ["none", "extra_info"]:
        feat = _simulate_session(true_effect=effect, random_state=1)
        r = run_test1_single_session(feat, decode_target="image_id")
        print(f"\n  ground truth = '{effect}'")
        print(f"    acc_early                        = {r['acc_early']:.3f}")
        print(f"    acc_late_actual   (descriptive)   = {r['acc_late_actual']:.3f}")
        print(f"    acc_late_extrapolated_null (desc.)= {r['acc_late_extrapolated_null']:.3f}")
        print(f"    acc_residual                      = {r['acc_residual']:.3f}")
        print(f"    residual_effect_vs_chance (PRIMARY)= {r['residual_effect_vs_chance']:+.3f}  "
              f"(p vs permutation null = {r['p_residual_vs_chance']:.4f})")
        if effect == "none":
            assert r["residual_effect_vs_chance"] < 0.05, \
                "SELF-CHECK FAILED: null case should show ~no residual effect above chance"
            assert r["p_residual_vs_chance"] > 0.01, \
                "SELF-CHECK FAILED: null case residual should not look significant"
        else:
            assert r["residual_effect_vs_chance"] > 0.05, \
                "SELF-CHECK FAILED: extra_info case should show residual effect above chance"
            assert r["p_residual_vs_chance"] < 0.05, \
                "SELF-CHECK FAILED: extra_info case residual should be significant"
    print("\n  [PASS] Test 1 statistical machinery correctly distinguishes "
          "'pure continuation' from 'genuine extra information' ground truths.")


def run_all_self_checks():
    self_check_test1()
    print("\n" + "=" * 70)
    print("自检通过，可以运行 run_test1_all_sessions() 跑真实数据了。")
    print("=" * 70)


# ======================================================================
# TEST 2: change vs no-change flashes, within session
# ======================================================================
#
# Test 1发现60-100ms携带了大量早窗口线性外推解释不了的图像身份信息。
# 这里进一步问：这部分额外信息是不是specifically跟"局部预测被打破"绑定
# (真正的prediction-error/surprise信号)，还是不管这次flash是否符合预期都
# 存在(常规的recurrent refinement)？
#
# 做法：按"这次flash相对上一次flash图像是否变化"把trial分成change(局部意外)
# 和no-change(局部符合预期)两组，各自独立重跑一遍Test 1的残差解码流程
# (同样的外推null、同样的permutation检验)，成对比较两组效应量：
#   - change >> no-change：额外信息specifically跟随局部预测违背，支持
#     预测编码/error-signal账户
#   - change ~ no-change：额外信息不管预期与否都存在，更像是每次flash都会
#     发生的常规recurrent sharpening，而不是专门针对意外刺激的信号

def run_test2_single_session(session_id, structures=DEFAULT_STRUCTURES, verbose=True):
    """
    复用build_session_features()已经算好的特征(早/晚窗口spike计数、
    is_change、image_id)，按is_change切成两半，各自独立重跑一遍Test 1的
    残差解码逻辑。
    """
    feat = build_session_features(session_id, structures, verbose=verbose)
    if feat is None:
        return None

    early, late = feat["early"], feat["late"]
    is_change = feat["is_change"]
    image_id = feat["image_id"]

    results = {}
    for label, mask in [("change", is_change), ("nochange", ~is_change)]:
        sub_early, sub_late, sub_labels = early[mask], late[mask], image_id[mask]

        vals, counts = np.unique(sub_labels, return_counts=True)
        keep_vals = vals[counts >= MIN_TRIALS_PER_IMAGE]
        keep_mask = np.isin(sub_labels, keep_vals)
        if keep_mask.sum() < 20 or len(keep_vals) < 2:
            if verbose:
                print(f"  [{session_id}/{label}] 可用trial不足，跳过")
            results[label] = None
            continue

        sub_early = sub_early[keep_mask]
        sub_late = sub_late[keep_mask]
        sub_labels = sub_labels[keep_mask]

        predicted_late = fit_extrapolation_null(sub_early, sub_late)
        residual = sub_late - predicted_late
        acc_residual = decode_accuracy(residual, sub_labels)

        effect = np.nan
        p_val = np.nan
        if not np.isnan(acc_residual):
            p_val, null_accs = residual_permutation_test(residual, sub_labels, acc_residual)
            if len(null_accs):
                effect = acc_residual - float(np.mean(null_accs))

        results[label] = {
            "n_trials_total": int(mask.sum()),
            "n_trials_used": len(sub_labels),
            "n_classes_used": len(keep_vals),
            "acc_residual": acc_residual,
            "p_residual_vs_chance": p_val,
            "residual_effect_vs_chance": effect,
        }

    return results


def run_test2_all_sessions(sessions=SESSIONS, structures=DEFAULT_STRUCTURES, verbose=True):
    rows = []
    for session_id in sessions:
        if verbose:
            print(f"[Test 3A] session {session_id}")
        r = run_test2_single_session(session_id, structures, verbose=verbose)
        if r is None:
            continue
        change_r, nochange_r = r.get("change"), r.get("nochange")
        if change_r is None or nochange_r is None:
            if verbose:
                print(f"  [{session_id}] 有一组trial数不足，从配对比较里剔除")
            continue
        rows.append({
            "session_id": session_id,
            "n_change_trials_used": change_r["n_trials_used"],
            "n_nochange_trials_used": nochange_r["n_trials_used"],
            "change_residual_effect": change_r["residual_effect_vs_chance"],
            "nochange_residual_effect": nochange_r["residual_effect_vs_chance"],
            "change_p": change_r["p_residual_vs_chance"],
            "nochange_p": nochange_r["p_residual_vs_chance"],
            "change_minus_nochange": (change_r["residual_effect_vs_chance"] -
                                       nochange_r["residual_effect_vs_chance"]),
        })

    df = pd.DataFrame(rows)
    diffs = df["change_minus_nochange"].dropna().values
    if len(diffs) >= 3:
        stat, p = stats.wilcoxon(diffs)
    else:
        stat, p = np.nan, np.nan

    return {
        "per_session": df,
        "median_change_minus_nochange": float(np.median(diffs)) if len(diffs) else np.nan,
        "wilcoxon_stat": stat,
        "wilcoxon_p": p,
        "n_sessions_usable": len(diffs),
    }




# ============================================================
# TEST 3: 正交子空间可视化
# ============================================================
#
# 用几何/可视化方式重新展示 TEST 1 的发现，灵感来自 Costa, Luo, Salvino,
# Ackert-Smith, Ibarra & Pinto (2025, bioRxiv 666672), "Cognitive processes
# are disentangled at cortex-wide scales"。
#
# 核心逻辑：在 60-100ms 残差空间里（即 TEST 1 里 late - 前馈外推预测 之后
# 剩下的部分），分别拟合两条方向：
#   - identity_axis：能最大程度区分 8 张图像身份的方向（LDA 第一主判别方向）
#   - change_axis：能最大程度区分 change vs no-change 的方向（逻辑回归权重）
# 然后问：这两条方向之间的夹角是多少？如果接近90度（正交），说明"图像身份"
# 信息和"是否change"信息各自占据独立的、互不干扰的活动维度——这跟 TEST 1
# 发现的"残差里图像身份信息巨大、change信息很小"是同一件事的几何表达，
# 但更直观。
#
# 输出：
#   1. 每个session的夹角（度数）+ 一个近似的置换检验
#   2. 一张散点图：把每个trial的残差活动投影到这两条轴上，
#      左图按图像身份上色，右图按change/no-change上色。
#      如果identity_axis和change_axis近似正交，左图应该沿x轴（identity_axis）
#      清楚分开成8撮颜色，右图沿y轴（change_axis）红蓝两色应该几乎完全重叠。
#
# 依赖：直接复用上面 TEST 1 已经定义好的 build_session_features /
# fit_extrapolation_null，保证跟 TEST 1 用的是完全一样的残差计算方式，
# 这样这张图就是 TEST 1 结果的另一种呈现，而不是一个新的、可能不一致的分析。
#
# 局限性（如实说明，别过度解读）：
# - 这里的"置换检验"跟 Costa et al. 原文的具体方法不完全一样（原文对同类型
#   的向量做shuffle重新估计null分布；这里为了实现简单，直接打乱is_change
#   标签重新拟合change_axis）。这个检验回答的问题更接近"change_axis是否
#   携带了真实的、非偶然的change相关信息"，而不是严格意义上的"两条轴是否
#   显著非正交"。在神经元数远多于类别数时，随机方向天然就会接近90度
#   （维度诅咒），所以这个置换检验的null分布本身可能已经紧紧聚集在90度
#   附近，解读时请以散点图和角度数值本身为主，置换p值仅供参考。

N_PERMUTATIONS_ANGLE = 50


def axis_angle_degrees(v1, v2):
    """两条方向向量之间的夹角，单位是度。0度=完全平行，90度=正交。"""
    v1n = v1 / np.linalg.norm(v1)
    v2n = v2 / np.linalg.norm(v2)
    cos_angle = np.clip(np.dot(v1n, v2n), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def compute_orthogonal_subspace_single_session(
    session_id, structures=DEFAULT_STRUCTURES,
    n_permutations=N_PERMUTATIONS_ANGLE, random_state=RANDOM_STATE, verbose=True
):
    """
    返回一个dict，包含：
      - angle_deg: identity_axis 和 change_axis 之间的夹角（度）
      - p_value: 置换检验p值（打乱is_change标签500次，看真实change_axis
                 与identity_axis的夹角，是否比打乱后的更"有结构"）
      - proj_df: 每个trial在两条轴上的投影坐标 + image_id + is_change，
                 用来画散点图
    """
    feat = build_session_features(session_id, structures, verbose=verbose)
    if feat is None:
        return None

    early, late = feat["early"], feat["late"]
    image_id = feat["image_id"]
    is_change = feat["is_change"]

    # 跟 Test 1 一样，只保留trial数足够的图像类别
    vals, counts = np.unique(image_id, return_counts=True)
    keep_vals = vals[counts >= MIN_TRIALS_PER_IMAGE]
    mask = np.isin(image_id, keep_vals)
    if mask.sum() < 20 or len(keep_vals) < 2:
        if verbose:
            print(f"  [{session_id}] 可用trial不足，跳过")
        return None

    early, late = early[mask], late[mask]
    image_id, is_change = image_id[mask], is_change[mask]

    # 跟 Test 1 完全一样的残差计算
    predicted_late = fit_extrapolation_null(early, late)
    residual = late - predicted_late

    # identity_axis: LDA 第一判别方向（在8类图像身份之间最大化区分度）
    lda = LinearDiscriminantAnalysis(n_components=1)
    lda.fit(residual, image_id)
    identity_axis = lda.scalings_[:, 0]

    # change_axis: 逻辑回归权重方向（区分change vs no-change）
    clf = LogisticRegression(max_iter=2000)
    clf.fit(residual, is_change)
    change_axis = clf.coef_[0]

    angle_deg = axis_angle_degrees(identity_axis, change_axis)

    # 近似置换检验：打乱is_change标签，重新拟合change_axis，看角度分布
    rng = np.random.default_rng(random_state)
    null_angles = np.zeros(n_permutations)
    for p in range(n_permutations):
        shuffled = rng.permutation(is_change)
        try:
            clf_null = LogisticRegression(max_iter=2000)
            clf_null.fit(residual, shuffled)
            null_angles[p] = axis_angle_degrees(identity_axis, clf_null.coef_[0])
        except ValueError:
            null_angles[p] = np.nan
    null_angles = null_angles[~np.isnan(null_angles)]
    # 双尾检验：真实角度离90度的距离，是否比打乱后离90度的距离更极端
    if len(null_angles):
        obs_dev = abs(angle_deg - 90)
        null_dev = np.abs(null_angles - 90)
        p_value = (np.sum(null_dev >= obs_dev) + 1) / (len(null_dev) + 1)
    else:
        p_value = np.nan

    proj_identity = residual @ (identity_axis / np.linalg.norm(identity_axis))
    proj_change = residual @ (change_axis / np.linalg.norm(change_axis))
    proj_df = pd.DataFrame({
        "proj_identity": proj_identity,
        "proj_change": proj_change,
        "image_id": image_id,
        "is_change": is_change,
    })

    return {
        "session_id": session_id,
        "angle_deg": angle_deg,
        "p_value": p_value,
        "null_angle_mean": float(np.mean(null_angles)) if len(null_angles) else np.nan,
        "proj_df": proj_df,
    }


def plot_orthogonal_projection(result, save_path):
    """画散点图：左图按图像身份上色，右图按change/no-change上色。"""
    proj_df = result["proj_df"]
    session_id = result["session_id"]
    angle_deg = result["angle_deg"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    ax = axes[0]
    codes = proj_df["image_id"].astype("category").cat.codes
    sc = ax.scatter(proj_df["proj_identity"], proj_df["proj_change"],
                     c=codes, cmap="tab10", s=8, alpha=0.5)
    ax.set_xlabel("Identity axis projection")
    ax.set_ylabel("Change axis projection")
    ax.set_title(f"colored by image identity \nsession {session_id}")

    ax2 = axes[1]
    colors = proj_df["is_change"].map({True: "crimson", False: "steelblue"})
    ax2.scatter(proj_df["proj_identity"], proj_df["proj_change"],
                c=colors, s=8, alpha=0.5)
    ax2.set_xlabel("Identity axis projection")
    ax2.set_ylabel("Change axis projection")
    ax2.set_title(f"colored by trial identity \n angle = {angle_deg:.1f}°")
    handles = [plt.Line2D([0], [0], marker="o", color="w",
                           markerfacecolor=c, label=l, markersize=6)
               for c, l in [("crimson", "change"), ("steelblue", "no-change")]]
    ax2.legend(handles=handles, loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def run_orthogonal_subspace_all_sessions(sessions=SESSIONS, structures=DEFAULT_STRUCTURES,
                                          verbose=True):
    rows = []
    fig_dir = OUTPUT_DIR / "orthogonal_subspace_figures"
    fig_dir.mkdir(exist_ok=True)

    for session_id in sessions:
        if verbose:
            print(f"[Orthogonal subspace] session {session_id}")
        result = compute_orthogonal_subspace_single_session(
            session_id, structures, verbose=verbose)
        if result is None:
            continue
        rows.append({
            "session_id": result["session_id"],
            "angle_deg": result["angle_deg"],
            "p_value": result["p_value"],
            "null_angle_mean": result["null_angle_mean"],
        })
        save_path = fig_dir / f"orthogonal_projection_{session_id}.png"
        plot_orthogonal_projection(result, save_path)
        if verbose:
            print(f"  -> 图已保存: {save_path}")

    df = pd.DataFrame(rows)
    if verbose:
        print("\n" + df.to_string())
        print(f"\n中位数夹角 = {df['angle_deg'].median():.1f}°"
              f"（90°=完全正交，0°/180°=完全平行）")
    out_path = OUTPUT_DIR / "orthogonal_subspace_angles.csv"
    df.to_csv(out_path, index=False)
    if verbose:
        print(f"  -> 数值结果已保存: {out_path}")
    return df


# ======================================================================
# 自检：用合成数据验证角度计算和投影逻辑是否正确
# ======================================================================

def _self_check():
    print("=" * 70)
    print("自检：用已知真值的合成数据验证正交子空间计算逻辑")
    print("=" * 70)
    rng = np.random.default_rng(0)
    n_trials, n_neurons, n_images = 400, 30, 8

    # 构造两个已知正交的方向
    true_identity_dir = rng.normal(size=n_neurons)
    true_identity_dir /= np.linalg.norm(true_identity_dir)
    # 构造一个与true_identity_dir正交的方向（Gram-Schmidt）
    raw = rng.normal(size=n_neurons)
    true_change_dir = raw - np.dot(raw, true_identity_dir) * true_identity_dir
    true_change_dir /= np.linalg.norm(true_change_dir)
    check_angle = axis_angle_degrees(true_identity_dir, true_change_dir)
    print(f"  构造的两条真值方向夹角 = {check_angle:.2f}°（应接近90）")
    assert abs(check_angle - 90) < 1e-6, "Gram-Schmidt构造失败"

    image_id = rng.integers(0, n_images, size=n_trials)
    is_change = rng.integers(0, 2, size=n_trials).astype(bool)

    # 沿着两条已知方向注入信号，其余维度纯噪音
    identity_signal = (image_id / n_images)[:, None] * true_identity_dir[None, :] * 5
    change_signal = is_change.astype(float)[:, None] * true_change_dir[None, :] * 5
    residual = identity_signal + change_signal + rng.normal(0, 1, size=(n_trials, n_neurons))

    lda = LinearDiscriminantAnalysis(n_components=1)
    lda.fit(residual, image_id)
    est_identity_axis = lda.scalings_[:, 0]

    clf = LogisticRegression(max_iter=2000)
    clf.fit(residual, is_change)
    est_change_axis = clf.coef_[0]

    est_angle = axis_angle_degrees(est_identity_axis, est_change_axis)
    print(f"  从数据估计出的两条轴夹角 = {est_angle:.1f}°（应接近90，允许估计误差）")
    assert 70 < est_angle < 110, (
        f"SELF-CHECK FAILED: 估计角度({est_angle:.1f}°)偏离真值(90°)过多"
    )
    print("\n  [PASS] 正交子空间计算逻辑通过自检。")




# ============================================================
# TEST 4: 群体活动轨迹与排序热图可视化
# ============================================================
#
# 支持任意脑区（视觉皮层 VISp / 丘脑 thalamus / 海马 hippocampus）。
# 神经元/spike数据直接用pynwb打开 behavior_ecephys_sessions/{session_id}/
# 下的原始.nwb文件读取（不经过unit_master_table.csv缓存，因为那份缓存
# 只保存了vbn_extraction.py提取时选定的脑区；这里改成读原始NWB，可以
# 现取任意结构），cortex/thalamus/hippocampus共用同一套代码，只是传入的
# 结构列表不同。trial/flash信息(get_trial_table)仍然复用上面TEST 1的实现。
#
# 三张图：
#   图A：群体活动低维轨迹（按图像身份 / 按change状态分组）
#   图B：按peak-latency排序的PSTH热图（change vs no-change发放顺序对照）
#   图C：轨迹端头相对flash onset(0ms)的距离曲线（欧氏距离+马氏距离，
#        Familiar/Novel + change/no-change两种分组）
#
# 【建议先跑】诊断函数，确认路径和字段名正确：
#     list_session_dir(1044385384)           # 确认.nwb文件在预期路径下
#     inspect_session_structures(1044385384) # 确认结构列名、各结构神经元数
# 如果session_id对不上，换成你自己manifest里实际的id。
#
# get_unit_table_nwb / get_spike_times_nwb 是本节专用的NWB直读版本，跟
# 上面TEST 1-3用的get_unit_table/get_spike_times是两套不同的数据读取路径
# （分别对应"任意结构、读原始NWB"和"只读vbn_extraction.py已提取的结构、
# 走本地缓存"），故意用不同名字区分，避免互相覆盖。


# ======================================================================
# 直接从本地NWB缓存读取任意结构的unit/spike数据
# ======================================================================

# NWB 解析结果的缓存策略（2026-10-07 起改为内存缓存）：
# 原来用 joblib.Memory 把每个session的全量 units/spikes 落盘（nwb_read_cache/），
# 约 0.9GB/session；扩样到 n=97 后磁盘（/data 仅剩几十GB）吃不消。
# 现在改成 lru_cache(maxsize=2) 只驻留内存：同一轮运行内重复调用照样命中，
# 只保留最近2个session（约2-4GB内存），换session时旧缓存自动逐出。
# 代价：跨轮运行不再复用解析结果，每轮TEST 4都要重新解析一遍NWB。

_SESSION_OBJ_CACHE = {}
_NWB_IO_CACHE = {}  # 必须保留io对象的引用，否则lazy-loaded的数据集会失效


def list_session_dir(session_id):
    """诊断用【建议第一步先跑这个】：列出某个session文件夹下的实际文件，
    确认路径结构和文件名跟预期一致（比如.nwb文件到底叫什么名字）。"""
    session_dir = RAW_CACHE_DIR / "behavior_ecephys_sessions" / str(session_id)
    print(f"session文件夹: {session_dir}")
    if not session_dir.exists():
        print("  该文件夹不存在！请检查 RAW_CACHE_DIR 和目录层级是否正确。")
        return []
    contents = sorted(session_dir.iterdir())
    for p in contents:
        print(f"  {p.name}")
    return contents


def _find_nwb_path(session_id):
    session_dir = RAW_CACHE_DIR / "behavior_ecephys_sessions" / str(session_id)
    if not session_dir.exists():
        raise FileNotFoundError(f"未找到session文件夹: {session_dir}")
    candidates = sorted(session_dir.glob("*.nwb"))
    if not candidates:
        raise FileNotFoundError(
            f"{session_dir} 下没有找到.nwb文件。实际内容："
            f"{[p.name for p in session_dir.iterdir()]}"
        )
    return candidates[0]


def _get_ecephys_session(session_id):
    """直接用pynwb打开对应session文件夹下的.nwb文件。不走AllenSDK的
    manifest缓存系统，因为本地数据是S3文件夹镜像格式
    (behavior_ecephys_sessions/{id}/*.nwb)，不是manifest格式。"""
    if session_id not in _SESSION_OBJ_CACHE:
        import pynwb
        nwb_path = _find_nwb_path(session_id)
        io = pynwb.NWBHDF5IO(str(nwb_path), mode="r", load_namespaces=True)
        nwbfile = io.read()
        _NWB_IO_CACHE[session_id] = io  # 保持io存活，避免lazy dataset失效
        _SESSION_OBJ_CACHE[session_id] = nwbfile
    return _SESSION_OBJ_CACHE[session_id]


def _resolve_structure_column(units_df, nwbfile):
    """在units表里找结构信息列；找不到就尝试从electrodes表通过
    peak_channel_id关联。返回 (带structure_acronym列的units_df, 找到的原始列名)。"""
    for candidate in ["structure_acronym", "location"]:
        if candidate in units_df.columns:
            return units_df.rename(columns={candidate: "structure_acronym"}), candidate

    electrodes_df = nwbfile.electrodes.to_dataframe()
    for candidate in ["structure_acronym", "location"]:
        if candidate in electrodes_df.columns and "peak_channel_id" in units_df.columns:
            merged = units_df.join(electrodes_df[[candidate]], on="peak_channel_id")
            return merged.rename(columns={candidate: "structure_acronym"}), candidate

    raise ValueError(
        "在units表和electrodes表里都没找到结构信息列。\n"
        f"units列名: {list(units_df.columns)}\n"
        f"electrodes列名: {list(electrodes_df.columns)}\n"
        "请先跑 inspect_session_structures() 查看这两个打印结果，"
        "找到实际存放结构acronym的那一列，再调整本函数里的candidate列表。"
    )


def inspect_session_structures(session_id):
    """诊断用【第二步】：打印units/electrodes表的实际列名、以及每个结构的
    神经元数量。建议在正式跑多结构分析前先跑一次，确认STRUCTURE_GROUPS里
    的acronym跟你数据里实际存在的一致。"""
    nwbfile = _get_ecephys_session(session_id)
    units_df = nwbfile.units.to_dataframe()
    print("units表列名：", list(units_df.columns))

    units_df, used_col = _resolve_structure_column(units_df, nwbfile)
    print(f"使用的结构信息列：{used_col}")

    counts = units_df["structure_acronym"].value_counts()
    print(f"\nsession {session_id} 各结构神经元数量：")
    print(counts)
    return counts


@lru_cache(maxsize=2)
def _load_units_and_spikes_raw(session_id):
    """从原始NWB读取该session**全部**结构的unit表(含structure_acronym)和
    spike_times字典。结果驻留内存(lru_cache, 只保留最近2个session)，
    同一轮运行内不管要哪个结构组都从内存里筛，不重新解析NWB。"""
    nwbfile = _get_ecephys_session(session_id)
    units_df = nwbfile.units.to_dataframe()
    units_df, _ = _resolve_structure_column(units_df, nwbfile)

    units_df = units_df.reset_index()
    if "id" in units_df.columns:
        units_df = units_df.rename(columns={"id": "unit_id"})
    elif "index" in units_df.columns:
        units_df = units_df.rename(columns={"index": "unit_id"})
    if "unit_id" not in units_df.columns:
        raise ValueError(
            f"无法确定unit_id列，reset_index后的列名为: {list(units_df.columns)}，"
            "请核对并调整这里的重命名逻辑。"
        )

    if "spike_times" not in units_df.columns:
        raise ValueError(
            f"units表里没有找到spike_times列，实际列名: {list(units_df.columns)}"
        )
    spike_times = {
        uid: np.asarray(st)
        for uid, st in zip(units_df["unit_id"], units_df["spike_times"])
    }

    keep_cols = ["unit_id", "structure_acronym"]
    return units_df[keep_cols], spike_times


def get_unit_table_nwb(session_id, structures, verbose=True):
    """跟原来接口一致：传入session_id和结构(分组名/acronym/acronym列表)，
    返回筛选后的unit表。内部直接读磁盘缓存的全量units，不重新连NWB。"""
    units_all, _ = _load_units_and_spikes_raw(session_id)
    structure_list = _as_structure_list(structures)
    filtered = units_all[units_all["structure_acronym"].isin(structure_list)].reset_index(drop=True)
    if verbose:
        print(f"  [{session_id}] 结构={structure_list} -> {len(filtered)}个神经元")
    return filtered


def get_spike_times_nwb(session_id, unit_ids):
    """跟原来接口一致：传入unit_id列表，返回 {unit_id: spike_times_array}。"""
    _, spikes_all = _load_units_and_spikes_raw(session_id)
    return {uid: spikes_all[uid] for uid in unit_ids if uid in spikes_all}


# 细分时间窗：从flash前20ms到flash后400ms，每10ms一个bin
TRAJ_WINDOW = (-0.02, 0.40)
BIN_SIZE = 0.01
MARKER_TIMES = [0.0, 0.02, 0.06, 0.10]

# 由 session_manifest.csv 自动生成（n=97：全基因型 wt/wt+Sst-Cre+Vip-Cre × 有VISp
# × 本地已下载 × mouse_id去重，2026-10-07，job 44895）。mouse_id / experience_level
# 两列对应 mouse / condition 字段。重生成方法：读 session_manifest.csv 的
# ecephys_session_id / mouse_id / experience_level 三列按下述格式打印。
SESSION_MOUSE_INFO = {
    # Familiar (48)
    1047969464: {"mouse": 509808, "condition": "Familiar"},
    1047977240: {"mouse": 524925, "condition": "Familiar"},
    1053718935: {"mouse": 527749, "condition": "Familiar"},
    1064400234: {"mouse": 544456, "condition": "Familiar"},
    1065437523: {"mouse": 544358, "condition": "Familiar"},
    1086200042: {"mouse": 554013, "condition": "Familiar"},
    1087720624: {"mouse": 556014, "condition": "Familiar"},
    1089296550: {"mouse": 556016, "condition": "Familiar"},
    1093638203: {"mouse": 560356, "condition": "Familiar"},
    1095138995: {"mouse": 558306, "condition": "Familiar"},
    1098119201: {"mouse": 563323, "condition": "Familiar"},
    1105543760: {"mouse": 567286, "condition": "Familiar"},
    1108334384: {"mouse": 570301, "condition": "Familiar"},
    1112302803: {"mouse": 572846, "condition": "Familiar"},
    1115077618: {"mouse": 570299, "condition": "Familiar"},
    1115086689: {"mouse": 574078, "condition": "Familiar"},
    1118327332: {"mouse": 574082, "condition": "Familiar"},
    1121406444: {"mouse": 574081, "condition": "Familiar"},
    1124507277: {"mouse": 577287, "condition": "Familiar"},
    1125937457: {"mouse": 578257, "condition": "Familiar"},
    1049273528: {"mouse": 521466, "condition": "Familiar"},
    1052342277: {"mouse": 530862, "condition": "Familiar"},
    1053709239: {"mouse": 532246, "condition": "Familiar"},
    1064415305: {"mouse": 536480, "condition": "Familiar"},
    1090800639: {"mouse": 555304, "condition": "Familiar"},
    1090803859: {"mouse": 553960, "condition": "Familiar"},
    1092283837: {"mouse": 560771, "condition": "Familiar"},
    1093642839: {"mouse": 553253, "condition": "Familiar"},
    1096620314: {"mouse": 560770, "condition": "Familiar"},
    1111013640: {"mouse": 568963, "condition": "Familiar"},
    1152632711: {"mouse": 599294, "condition": "Familiar"},
    1044385384: {"mouse": 524761, "condition": "Familiar"},
    1055221968: {"mouse": 533537, "condition": "Familiar"},
    1055240613: {"mouse": 533539, "condition": "Familiar"},
    1062755779: {"mouse": 541234, "condition": "Familiar"},
    1065449881: {"mouse": 544838, "condition": "Familiar"},
    1067588044: {"mouse": 544836, "condition": "Familiar"},
    1081079981: {"mouse": 548720, "condition": "Familiar"},
    1081090969: {"mouse": 548721, "condition": "Familiar"},
    1099598937: {"mouse": 560962, "condition": "Familiar"},
    1104052767: {"mouse": 560964, "condition": "Familiar"},
    1108335514: {"mouse": 571520, "condition": "Familiar"},
    1116941914: {"mouse": 576323, "condition": "Familiar"},
    1118324999: {"mouse": 576324, "condition": "Familiar"},
    1119946360: {"mouse": 578003, "condition": "Familiar"},
    1128520325: {"mouse": 585326, "condition": "Familiar"},
    1130113579: {"mouse": 579993, "condition": "Familiar"},
    1139846596: {"mouse": 585329, "condition": "Familiar"},
    # Novel (49)
    1048189115: {"mouse": 509808, "condition": "Novel"},
    1048196054: {"mouse": 524925, "condition": "Novel"},
    1053941483: {"mouse": 527749, "condition": "Novel"},
    1064644573: {"mouse": 544456, "condition": "Novel"},
    1065905010: {"mouse": 544358, "condition": "Novel"},
    1086410738: {"mouse": 554013, "condition": "Novel"},
    1087992708: {"mouse": 556014, "condition": "Novel"},
    1093867806: {"mouse": 560356, "condition": "Novel"},
    1095340643: {"mouse": 558306, "condition": "Novel"},
    1105798776: {"mouse": 567286, "condition": "Novel"},
    1108531612: {"mouse": 570301, "condition": "Novel"},
    1112515874: {"mouse": 572846, "condition": "Novel"},
    1115356973: {"mouse": 570299, "condition": "Novel"},
    1115368723: {"mouse": 574078, "condition": "Novel"},
    1118508667: {"mouse": 574082, "condition": "Novel"},
    1121607504: {"mouse": 574081, "condition": "Novel"},
    1122903357: {"mouse": 570302, "condition": "Novel"},
    1124285719: {"mouse": 577287, "condition": "Novel"},
    1125713722: {"mouse": 578257, "condition": "Novel"},
    1049514117: {"mouse": 521466, "condition": "Novel"},
    1052533639: {"mouse": 530862, "condition": "Novel"},
    1053925378: {"mouse": 532246, "condition": "Novel"},
    1064639378: {"mouse": 536480, "condition": "Novel"},
    1091039376: {"mouse": 553960, "condition": "Novel"},
    1091039902: {"mouse": 555304, "condition": "Novel"},
    1092466205: {"mouse": 560771, "condition": "Novel"},
    1093864136: {"mouse": 553253, "condition": "Novel"},
    1096935816: {"mouse": 560770, "condition": "Novel"},
    1111216934: {"mouse": 568963, "condition": "Novel"},
    1152811536: {"mouse": 599294, "condition": "Novel"},
    1044594870: {"mouse": 524761, "condition": "Novel"},
    1051155866: {"mouse": 524760, "condition": "Novel"},
    1055403683: {"mouse": 533537, "condition": "Novel"},
    1055415082: {"mouse": 533539, "condition": "Novel"},
    1063010385: {"mouse": 541234, "condition": "Novel"},
    1065908084: {"mouse": 544838, "condition": "Novel"},
    1067781390: {"mouse": 544836, "condition": "Novel"},
    1071300149: {"mouse": 548465, "condition": "Novel"},
    1081429294: {"mouse": 548720, "condition": "Novel"},
    1081431006: {"mouse": 548721, "condition": "Novel"},
    1104297538: {"mouse": 560964, "condition": "Novel"},
    1108528422: {"mouse": 571520, "condition": "Novel"},
    1109889304: {"mouse": 568022, "condition": "Novel"},
    1117148442: {"mouse": 576323, "condition": "Novel"},
    1118512505: {"mouse": 576324, "condition": "Novel"},
    1120251466: {"mouse": 578003, "condition": "Novel"},
    1128719842: {"mouse": 585326, "condition": "Novel"},
    1130349290: {"mouse": 579993, "condition": "Novel"},
    1140102579: {"mouse": 585329, "condition": "Novel"},
}


# ======================================================================
# 数据提取：trial筛选（沿用你原来的逻辑，跟脑区无关）+ 细分bin spike计数
# ======================================================================

def get_filtered_trials_and_spikes(session_id, structures, verbose=True):
    trials = get_trial_table(session_id)
    trials = trials[~trials["is_omission"]].copy()
    too_early_response = trials["response_latency"] < LATE_WINDOW[1]
    trials = trials[~too_early_response.fillna(False)]
    if len(trials) < 20:
        if verbose:
            print(f"  [{session_id}] 可用trial不足，跳过")
        return None

    units = get_unit_table_nwb(session_id, structures, verbose=verbose)
    unit_ids = units["unit_id"].tolist()
    if len(unit_ids) < MIN_NEURONS:
        if verbose:
            print(f"  [{session_id}] 结构={structures} 神经元数不足({len(unit_ids)})，跳过")
        return None

    spikes = get_spike_times_nwb(session_id, unit_ids)
    return trials, unit_ids, spikes


def build_time_binned_tensor(trials, unit_ids, spikes, window=TRAJ_WINDOW, bin_size=BIN_SIZE):
    event_times = trials["change_time"].values
    n_bins = int(round((window[1] - window[0]) / bin_size))
    bin_edges = window[0] + np.arange(n_bins + 1) * bin_size
    n_trials = len(event_times)
    n_neurons = len(unit_ids)

    tensor = np.zeros((n_trials, n_bins, n_neurons))
    for j, uid in enumerate(unit_ids):
        st = np.sort(np.asarray(spikes.get(uid, np.array([]))))
        for i, t0 in enumerate(event_times):
            idxs = np.searchsorted(st, t0 + bin_edges)
            tensor[i, :, j] = np.diff(idxs)
    return tensor, bin_edges


# ======================================================================
# 图A：低维群体轨迹
# ======================================================================

def compute_condition_trajectories(tensor, image_id, is_change, max_images=8):
    vals, counts = np.unique(image_id, return_counts=True)
    keep_vals = vals[counts >= MIN_TRIALS_PER_IMAGE][:max_images]

    traj_identity = {}
    for img in keep_vals:
        mask = image_id == img
        if mask.sum() < 5:
            continue
        traj_identity[img] = tensor[mask].mean(axis=0)

    traj_change = {}
    if is_change.sum() >= 5:
        traj_change["change"] = tensor[is_change].mean(axis=0)
    if (~is_change).sum() >= 5:
        traj_change["no-change"] = tensor[~is_change].mean(axis=0)

    return traj_identity, traj_change


def project_trajectories_to_pca(traj_identity, traj_change, n_components=2):
    all_mats = list(traj_identity.values()) + list(traj_change.values())
    stacked = np.vstack(all_mats)
    mean_ = stacked.mean(axis=0)
    std_ = stacked.std(axis=0)
    std_[std_ == 0] = 1.0
    stacked_z = (stacked - mean_) / std_

    pca = PCA(n_components=n_components)
    pca.fit(stacked_z)

    def project(mat):
        return pca.transform((mat - mean_) / std_)

    traj_identity_2d = {k: project(v) for k, v in traj_identity.items()}
    traj_change_2d = {k: project(v) for k, v in traj_change.items()}
    return traj_identity_2d, traj_change_2d, pca


def plot_trajectories(traj_identity_2d, traj_change_2d, bin_edges, session_id, structure_label, save_path):
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    marker_idxs = [int(np.argmin(np.abs(bin_centers - t))) for t in MARKER_TIMES]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    cmap = plt.get_cmap("tab10")

    ax = axes[0]
    for i, (img, traj) in enumerate(traj_identity_2d.items()):
        color = cmap(i % 10)
        ax.plot(traj[:, 0], traj[:, 1], "-", color=color, alpha=0.85,
                 linewidth=1.5, label=str(img))
        ax.scatter(traj[marker_idxs, 0], traj[marker_idxs, 1], color=color,
                    s=25, zorder=5, edgecolor="k", linewidth=0.3)
    ax.set_title(f"trajectory by image identity [{structure_label}]\nsession {session_id}")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(fontsize=6, ncol=2, title="image_id")

    ax2 = axes[1]
    colors = {"change": "crimson", "no-change": "steelblue"}
    for label, traj in traj_change_2d.items():
        color = colors.get(label, "gray")
        ax2.plot(traj[:, 0], traj[:, 1], "-", color=color, alpha=0.9,
                  linewidth=2, label=label)
        ax2.scatter(traj[marker_idxs, 0], traj[marker_idxs, 1], color=color,
                     s=30, zorder=5, edgecolor="k", linewidth=0.3)
    ax2.set_title(f"trajectory: change vs no-change [{structure_label}]")
    ax2.set_xlabel("PC1")
    ax2.set_ylabel("PC2")
    ax2.legend(fontsize=8)

    fig.suptitle("points: flash onset(0ms) / 20ms / 60ms / 100ms", fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ======================================================================
# 图B：按peak-latency排序的PSTH热图
# ======================================================================

def plot_sorted_heatmap(tensor, bin_edges, is_change, session_id, structure_label, save_path):
    avg_change = tensor[is_change].mean(axis=0).T
    avg_nochange = tensor[~is_change].mean(axis=0).T

    combined_min = np.minimum(avg_change.min(axis=1, keepdims=True),
                               avg_nochange.min(axis=1, keepdims=True))
    combined_max = np.maximum(avg_change.max(axis=1, keepdims=True),
                               avg_nochange.max(axis=1, keepdims=True))
    span = np.where(combined_max - combined_min == 0, 1, combined_max - combined_min)
    norm_change = (avg_change - combined_min) / span
    norm_nochange = (avg_nochange - combined_min) / span

    order1 = np.argsort(np.argmax(avg_change, axis=1))
    order2 = np.argsort(np.argmax(avg_nochange, axis=1))

    bin_centers_ms = ((bin_edges[:-1] + bin_edges[1:]) / 2) * 1000

    fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharex=True)
    extent = [bin_centers_ms[0], bin_centers_ms[-1], norm_change.shape[0], 0]

    axes[0].imshow(norm_change[order1], aspect="auto", cmap="viridis", extent=extent)
    axes[0].set_title("change\n(按自身peak排序)")
    axes[1].imshow(norm_nochange[order1], aspect="auto", cmap="viridis", extent=extent)
    axes[1].set_title("no-change\n(沿用change的排序)")
    im2 = axes[2].imshow(norm_nochange[order2], aspect="auto", cmap="viridis", extent=extent)
    axes[2].set_title("no-change\n(按自身peak排序)")

    for ax in axes:
        ax.set_xlabel("time from flash onset (ms)")
        ax.axvline(60, color="w", linestyle="--", linewidth=0.8)
    axes[0].set_ylabel("neuron (sorted)")

    fig.suptitle(f"session {session_id} [{structure_label}]", fontsize=9)
    fig.colorbar(im2, ax=axes, shrink=0.7, label="normalized activity")
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ======================================================================
# 图C：轨迹端头距离0ms起点的距离曲线
# ======================================================================

def compute_distance_from_origin(traj_2d_dict, bin_edges, origin_time=0.0):
    """同时计算欧氏距离和马氏距离(考虑各维度协方差后的距离，对轨迹在
    PCA空间里各方向方差不同的情况更稳健)。
    返回 (euclidean_distances, mahalanobis_distances, bin_centers)。"""
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    origin_idx = int(np.argmin(np.abs(bin_centers - origin_time)))

    all_points = np.vstack(list(traj_2d_dict.values()))
    cov = np.cov(all_points, rowvar=False)
    try:
        inv_cov = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        inv_cov = np.linalg.pinv(cov)

    euclidean_distances = {}
    mahalanobis_distances = {}
    for label, traj in traj_2d_dict.items():
        origin_point = traj[origin_idx]
        diff = traj - origin_point[None, :]
        euclidean_distances[label] = np.linalg.norm(diff, axis=1)
        mahalanobis_distances[label] = np.array([
            mahalanobis(traj[i], origin_point, inv_cov) for i in range(traj.shape[0])
        ])
    return euclidean_distances, mahalanobis_distances, bin_centers


def average_distance_across_labels(distances_dict):
    stacked = np.vstack(list(distances_dict.values()))
    return stacked.mean(axis=0)


def compute_session_distance_curves(session_id, structures, verbose=True):
    """计算单个session的距离曲线，欧氏距离和马氏距离都算。"""
    data = get_filtered_trials_and_spikes(session_id, structures, verbose=verbose)
    if data is None:
        return None
    trials, unit_ids, spikes = data

    tensor, bin_edges = build_time_binned_tensor(trials, unit_ids, spikes)
    image_id = trials["image_id"].values
    is_change = trials["is_change"].values.astype(bool)

    traj_identity, traj_change = compute_condition_trajectories(tensor, image_id, is_change)
    if len(traj_identity) < 2:
        if verbose:
            print(f"  [{session_id}] 身份轨迹数不足，跳过距离曲线")
        return None

    traj_identity_2d, traj_change_2d, _ = project_trajectories_to_pca(traj_identity, traj_change)

    identity_dist_euc, identity_dist_mah, bin_centers = compute_distance_from_origin(traj_identity_2d, bin_edges)
    identity_avg_curve_euclidean = average_distance_across_labels(identity_dist_euc)
    identity_avg_curve_mahalanobis = average_distance_across_labels(identity_dist_mah)

    change_curves_euclidean = {}
    change_curves_mahalanobis = {}
    if len(traj_change_2d) == 2:
        change_dist_euc, change_dist_mah, _ = compute_distance_from_origin(traj_change_2d, bin_edges)
        change_curves_euclidean = change_dist_euc
        change_curves_mahalanobis = change_dist_mah

    return {
        "bin_centers_ms": bin_centers * 1000,
        "identity_avg_curve_euclidean": identity_avg_curve_euclidean,
        "identity_avg_curve_mahalanobis": identity_avg_curve_mahalanobis,
        "change_curves_euclidean": change_curves_euclidean,
        "change_curves_mahalanobis": change_curves_mahalanobis,
    }


def plot_distance_from_origin_curves(all_session_results, structure_label, save_path):
    """2x2布局：上排欧氏距离，下排马氏距离。"""
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5))

    mouse_ids = sorted(set(v["mouse"] for v in SESSION_MOUSE_INFO.values()))
    mouse_colors = {m: plt.get_cmap("tab10")(i) for i, m in enumerate(mouse_ids)}
    cmap2 = plt.get_cmap("tab10")

    metric_rows = [
        ("identity_avg_curve_euclidean", "change_curves_euclidean", "Euclidean distance"),
        ("identity_avg_curve_mahalanobis", "change_curves_mahalanobis", "Mahalanobis distance"),
    ]

    for row, (identity_key, change_key, metric_label) in enumerate(metric_rows):
        ax_left, ax_right = axes[row, 0], axes[row, 1]

        for session_id, res in all_session_results.items():
            if res is None or session_id not in SESSION_MOUSE_INFO:
                continue
            info = SESSION_MOUSE_INFO[session_id]
            color = mouse_colors[info["mouse"]]
            linestyle = "-" if info["condition"] == "Familiar" else "--"
            ax_left.plot(res["bin_centers_ms"], res[identity_key],
                         color=color, linestyle=linestyle, alpha=0.9, linewidth=1.8,
                         label=f"mouse {info['mouse']} - {info['condition']}")

        ax_left.axvline(0, color="gray", linestyle=":", linewidth=0.8)
        ax_left.axvline(60, color="gray", linestyle=":", linewidth=0.8)
        ax_left.set_xlabel("time from stim onset (ms)")
        ax_left.set_ylabel(f"{metric_label} from 0ms position")
        ax_left.set_title(f"by image identity — {metric_label} [{structure_label}]")
        ax_left.legend(fontsize=6, ncol=1)

        for i, (session_id, res) in enumerate(all_session_results.items()):
            if res is None or not res[change_key]:
                continue
            color = cmap2(i % 10)
            for label, dist in res[change_key].items():
                ls = "-" if label == "change" else "--"
                ax_right.plot(res["bin_centers_ms"], dist, color=color, linestyle=ls,
                              alpha=0.75, linewidth=1.3, label=f"{session_id} - {label}")

        ax_right.axvline(0, color="gray", linestyle=":", linewidth=0.8)
        ax_right.axvline(60, color="gray", linestyle=":", linewidth=0.8)
        ax_right.set_xlabel("time from stim onset (ms)")
        ax_right.set_ylabel(f"{metric_label} from 0ms position")
        ax_right.set_title(f"change vs no-change — {metric_label} [{structure_label}]")
        ax_right.legend(fontsize=5, ncol=2)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def run_distance_curve_analysis(structures, structure_label, sessions=SESSIONS, verbose=True):
    all_results = {}
    for session_id in sessions:
        if verbose:
            print(f"[Distance-from-origin][{structure_label}] session {session_id}")
        all_results[session_id] = compute_session_distance_curves(session_id, structures, verbose=verbose)

    fig_dir = OUTPUT_DIR / "trajectory_and_heatmap_figures" / structure_label
    fig_dir.mkdir(parents=True, exist_ok=True)
    save_path = fig_dir / "distance_from_origin_curves.png"
    plot_distance_from_origin_curves(all_results, structure_label, save_path)
    if verbose:
        print(f"  -> 距离曲线汇总图已保存: {save_path}")
    return all_results


# ======================================================================
# 主流程：现在按结构组循环，每个结构组输出到自己的子文件夹
# ======================================================================

def run_visualization_single_session(session_id, structures, structure_label, verbose=True):
    data = get_filtered_trials_and_spikes(session_id, structures, verbose=verbose)
    if data is None:
        return
    trials, unit_ids, spikes = data

    tensor, bin_edges = build_time_binned_tensor(trials, unit_ids, spikes)
    image_id = trials["image_id"].values
    is_change = trials["is_change"].values.astype(bool)

    fig_dir = OUTPUT_DIR / "trajectory_and_heatmap_figures" / structure_label
    fig_dir.mkdir(parents=True, exist_ok=True)

    traj_identity, traj_change = compute_condition_trajectories(tensor, image_id, is_change)
    if len(traj_identity) >= 2 and len(traj_change) == 2:
        traj_identity_2d, traj_change_2d, _ = project_trajectories_to_pca(traj_identity, traj_change)
        save_path_a = fig_dir / f"trajectory_{session_id}.png"
        plot_trajectories(traj_identity_2d, traj_change_2d, bin_edges, session_id, structure_label, save_path_a)
        if verbose:
            print(f"  -> 轨迹图已保存: {save_path_a}")
    elif verbose:
        print(f"  [{session_id}][{structure_label}] 条件数不足，跳过轨迹图")

    if is_change.sum() >= 5 and (~is_change).sum() >= 5:
        save_path_b = fig_dir / f"sorted_heatmap_{session_id}.png"
        plot_sorted_heatmap(tensor, bin_edges, is_change, session_id, structure_label, save_path_b)
        if verbose:
            print(f"  -> 排序热图已保存: {save_path_b}")
    elif verbose:
        print(f"  [{session_id}][{structure_label}] change/no-change trial不足，跳过热图")


def run_visualization_all_sessions(structure_groups=("cortex", "thalamus", "hippocampus"),
                                    sessions=SESSIONS, verbose=True):
    # 2026-10-07 循环顺序改为 session 外层、结构组内层：
    # NWB解析结果现在只驻留内存(lru_cache, maxsize=2)，必须先把一个session的
    # 所有结构组全部算完再换下一个，否则缓存颠簸会导致每个session被重复解析多次。
    # 距离曲线的跨session汇总因此推迟到所有session算完后，按结构组分别出图。
    distance_results = {label: {} for label in structure_groups}
    for session_id in sessions:
        for structure_label in structure_groups:
            structures = STRUCTURE_GROUPS[structure_label]
            if verbose:
                print(f"[Trajectory & heatmap][{structure_label}] session {session_id}")
            run_visualization_single_session(session_id, structures, structure_label, verbose=verbose)
            if verbose:
                print(f"[Distance-from-origin][{structure_label}] session {session_id}")
            distance_results[structure_label][session_id] = compute_session_distance_curves(
                session_id, structures, verbose=verbose)

    for structure_label in structure_groups:
        fig_dir = OUTPUT_DIR / "trajectory_and_heatmap_figures" / structure_label
        fig_dir.mkdir(parents=True, exist_ok=True)
        save_path = fig_dir / "distance_from_origin_curves.png"
        plot_distance_from_origin_curves(distance_results[structure_label], structure_label, save_path)
        if verbose:
            print(f"  -> 距离曲线汇总图已保存: {save_path}")


# ============================================================
# MAIN：依次跑 TEST 1 - TEST 4
# （PART 1的群体活动报告在模块加载时已经跑完，见上面PART 1小节）
# ============================================================

if __name__ == "__main__":
    # 第一次跑建议先取消注释，确认TEST 1的统计逻辑通过自检(不碰真实数据)：
    # run_all_self_checks()  # 已于 2026-09-18 在 job 44448 中通过，保持`注释`状态

    # ---- TEST 1: 外推残差解码 ----
    print("\n" + "#" * 70)
    print("# RUNNING TEST 1: extrapolation-residual decoding")
    print("#" * 70)
    test1_summary = run_test1_all_sessions()
    for target, s in test1_summary.items():
        print(f"\n=== TEST 1 summary: decode_target = {target} ===")
        print(s["per_session"].to_string())
        print(f"median(residual effect vs chance) = {s['median_residual_effect_vs_chance']:.4f}, "
              f"Wilcoxon p = {s['wilcoxon_p']}, n_sessions = {s['n_sessions_usable']}")
        out_path = OUTPUT_DIR / f"test1_{target}.csv"
        s["per_session"].to_csv(out_path, index=False)
        print(f"  -> saved to {out_path}")

    # ---- TEST 2: change vs no-change的残差效应对比 ----
    # 2026-10-07 起停用（由lishuhua决定）：TEST 2 是 TEST 1 的分组对照补充，
    # 发现5的主结论由 TEST 1 承载。砍掉省约1.5h(n=97)。想恢复取消注释即可。
    # print("\n" + "#" * 70)
    # print("# RUNNING TEST 2: change vs no-change flashes, within session")
    # print("#" * 70)
    # test2_summary = run_test2_all_sessions()
    # print("\n" + test2_summary["per_session"].to_string())
    # print(f"\nmedian(change - nochange residual effect) = "
    #       f"{test2_summary['median_change_minus_nochange']:.4f}")
    # print(f"Wilcoxon p = {test2_summary['wilcoxon_p']}, "
    #       f"n_sessions = {test2_summary['n_sessions_usable']}")
    # out_path = OUTPUT_DIR / "test2_change_vs_nochange.csv"
    # test2_summary["per_session"].to_csv(out_path, index=False)
    # print(f"  -> saved to {out_path}")

    # ---- TEST 3: 正交子空间可视化 ----
    print("\n" + "#" * 70)
    print("# RUNNING TEST 3: orthogonal subspace visualization")
    print("#" * 70)
    _self_check()
    print()
    run_orthogonal_subspace_all_sessions()

    # ---- TEST 4: 群体活动轨迹与排序热图可视化 ----
    print("\n" + "#" * 70)
    print("# RUNNING TEST 4: trajectory & sorted heatmap visualization")
    print("#" * 70)
    # 建议第一次跑之前，先对一两个session核实结构名是否符合预期：
    # inspect_session_structures(1044385384)
    run_visualization_all_sessions()
