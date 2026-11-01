"""
template_matching.py —— 自发活动"模板匹配 / 模式重激活"分析（方案 A 最小可行版）
====================================================================================

科学假说（先写死，再动手）：
    如果自发活动扮演"先验"（CMSA 框架：皮层预先排练了一套活动模式库，
    刺激只是从库里选中并调制一个现成模式），那么灰屏期间——没有任何
    视觉输入——的瞬时群体状态，应该比随机更频繁地"游荡到"刺激诱发
    模式附近。

    预期：自发状态与诱发模板的相似度显著高于打乱对照（null）。
    若看不到，或偏向程度与经验（Familiar/Novel）无关，则"自发=先验"
    在本数据集里不成立。

本脚本只做【单 session 最小版】（Steps 0-4）：
    Step 1  对 8 张图各建一个诱发模板（trial 平均的群体向量）
    Step 2  在灰屏长段上滑窗取瞬时群体向量，算与 8 个模板的余弦相似度
    Step 3  循环平移 null：保留每个神经元的发放率、打烂跨神经元协同结构
    Step 4  出图：真实 vs null 的"最大相似度"分布 + 最佳匹配图片的占比

全队列扩展（Step 5，按 Familiar/Novel、基因型分层做 Wilcoxon）确认
单 session 逻辑正确后再加；届时必须走 sbatch，不在登录节点跑。

用法：
    python template_matching.py            # 默认跑 SESSION_ID = 1044385384

输出（在 OUTPUT_DIR/template_matching_figures/ 下）：
    {session_id}_template_matching.png     双面板图：相似度分布 + 最佳匹配占比

数据原料（全部来自提取管线的缓存，不碰原始 NWB）：
    session_cache/{sid}_spikes.h5    {unit_id: spike_times}（已过质量筛选）
    session_cache/{sid}_trials.csv   image_name / start_time / is_change / active ...
    session_cache/{sid}_epochs.csv   含 gray_screen_long 行（is_spontaneous_like=True）
    unit_master_table.csv            取该 session 的 VISp 神经元子集

参考先例（查新用）：Berkes et al. 2011 Science（自发活动统计随经验趋近
自然刺激）；Luczak 等的 packet 工作。我们的差异点：显式的经验分组轴。
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 服务器无显示环境
import matplotlib.pyplot as plt

# 复用提取管线里已验证的读取函数和路径常量（import 是安全的：
# run_extraction_pipeline() 在 if __name__ == "__main__" 保护之下）
from vbn_extraction import (
    OUTPUT_DIR,
    load_session_cache,          # 一次读齐某个 session 的 spikes/trials/epochs/behavior
    get_spontaneous_windows,     # 从 epochs 里挑出足够长的灰屏段
)

# ============================================================
# 参数（全部集中在顶部，方便调）
# ============================================================

SESSION_ID = 1044385384     # 单 session 调试用的锚点 session（wt/wt Familiar）

# 小规模试点名单：wt/wt 里 Familiar/Novel 各 5 个（取自 n=36 manifest，
# 含锚点 1044385384）。目的：看效应的跨 session 一致性、两组有没有
# 方向性差异的苗头。这一步还只是试点，不是正式全队列分析。
PILOT_SESSIONS = {
    "Familiar": [1044385384, 1055221968, 1055240613, 1062755779, 1065449881],
    "Novel":    [1044594870, 1051155866, 1055403683, 1055415082, 1063010385],
}

STRUCTURE = "VISp"          # 模板和自发状态都只用 V1 神经元

EVOKED_WINDOW = (0.0, 0.25)  # 建模板用的时间窗：flash 出现后 0-250ms
                             # （覆盖整个刺激呈现期，和 PART 1 的口径一致）

WINDOW_SIZE = 0.05          # 灰屏滑窗宽度（秒）
WINDOW_STEP = 0.025         # 滑窗步长（秒），即相邻窗口重叠一半。
                            # 实现约定：先把 spike 按 WINDOW_STEP 分辨率离散化，
                            # 每个滑窗 = WINDOW_SIZE/WINDOW_STEP 个 bin 求和，
                            # 所以 WINDOW_SIZE 必须能被 WINDOW_STEP 整除。

N_NULL_SHIFTS = 100         # 循环平移 null 的次数。p 值分辨率 = 1/(N+1)：
                            # 20 次最小只能报 p≈0.048，100 次可分辨到 p≈0.01。
                            # 单 session 跑 100 次约几分钟；全队列版再按需加大

RANDOM_STATE = 42           # 固定随机种子，保证结果可复现

FIG_DIR = OUTPUT_DIR / "template_matching_figures"


# ============================================================
# Step 1: 诱发模板
# ============================================================

def build_evoked_templates(spike_times, unit_ids, trials, window=EVOKED_WINDOW):
    """对每张图片建一个诱发模板 = 该图所有 trial 在 window 内的平均群体 spike 计数向量。

    返回:
        templates: (n_images, n_units) 的数组，每行一张图的模板
        image_names: 与行对应的图片名列表
    模板只刻画"这张图引起什么样的群体反应"，change/非切换拍都计入。
    """
    t0, t1 = window
    # active 列标记主任务 trial；防御列缺失或全 NaN 的情况
    if "active" in trials.columns and trials["active"].notna().any():
        trials = trials[trials["active"].fillna(True)]

    # 只保留 8 张真实图片的 trial：
    # - image_name 为 NaN 的行来自非图片刺激块（receptive field 的 gabor 等）；
    # - 'omitted' 是 omission 拍（该出现的图被故意省略），没有真实视觉输入，
    #   不能用来建"诱发模板"（omission 反应本身是另一个有趣的问题，暂不混入）。
    trials = trials[trials["image_name"].notna() & (trials["image_name"] != "omitted")]

    image_names = sorted(trials["image_name"].unique())
    templates = np.zeros((len(image_names), len(unit_ids)))

    for i, img in enumerate(image_names):
        starts = trials.loc[trials["image_name"] == img, "start_time"].values
        for j, uid in enumerate(unit_ids):
            st = spike_times[uid]
            # searchsorted 利用 spike times 已排序的性质，避免逐 trial 循环切片
            counts = np.array([
                np.searchsorted(st, s + t1) - np.searchsorted(st, s + t0)
                for s in starts
            ])
            templates[i, j] = counts.mean()

    return templates, image_names


# ============================================================
# Step 2: 灰屏滑窗群体向量 + 余弦相似度
# ============================================================

def bin_spontaneous_activity(spike_times, unit_ids, start, end,
                             bin_size=WINDOW_STEP):
    """把灰屏段内每个神经元的 spike train 切成等宽 bin 的计数矩阵。

    返回 (n_bins, n_units) 数组和 bin 边界。滑窗求和、null 平移都在
    这个离散化矩阵上做——这是整个分析的计算主干，只离散化一次。
    bin 分辨率取 WINDOW_STEP（25ms），比滑窗宽度细，保证窗口能按
    步长整数 bin 滑动。
    """
    edges = np.arange(start, end, bin_size)
    binned = np.zeros((len(edges) - 1, len(unit_ids)))
    for j, uid in enumerate(unit_ids):
        binned[:, j], _ = np.histogram(spike_times[uid], bins=edges)
    return binned, edges


def sliding_window_vectors(binned, win_bins):
    """对 (n_bins, n_units) 的 bin 计数矩阵做滑窗求和（每次滑动 1 个 bin），
    返回 (n_windows, n_units) 的群体向量序列。

    用 cumsum 做 O(n) 滑窗求和，避免逐窗口切片相加。
    """
    c = np.vstack([np.zeros((1, binned.shape[1])), np.cumsum(binned, axis=0)])
    return c[win_bins:] - c[:-win_bins]


def cosine_sim_to_templates(vectors, templates):
    """每个滑窗向量对每个模板算余弦相似度。

    vectors:   (n_windows, n_units)
    templates: (n_images, n_units)
    返回 (n_windows, n_images)。

    选余弦而不用欧氏距离的原因：余弦对整体幅度不敏感（只看方向），
    灰屏期整体发放率和刺激期本来就不同——我们关心的是群体活动的
    "形状"像不像模板，而不是幅度。
    """
    v_norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    t_norm = np.linalg.norm(templates, axis=1, keepdims=True)
    # 防御除零：全零窗口（灰屏里全体沉默的时刻）相似度定义为 0
    v_norm[v_norm == 0] = np.inf
    t_norm[t_norm == 0] = np.inf
    return (vectors / v_norm) @ (templates / t_norm).T


# ============================================================
# Step 3: 循环平移 null
# ============================================================

def circular_shift_null(binned, n_shifts=N_NULL_SHIFTS, rng=None):
    """循环平移 null：每个神经元的 bin 计数序列独立地循环平移一个随机量。

    保留的东西：每个神经元自身的发放率、粗略的时间结构（自相关）；
    打烂的东西：跨神经元的协同结构（同一时刻谁和谁一起放）。
    所以"真实 > null"才能归因于群体层面的协同模式，而不是发放率差异。

    返回生成器，每次 yield 一个平移后的 (n_bins, n_units) 矩阵。

    注：平移在 bin 分辨率上做（而非原始 spike 时间），是对标准做法的
    粗粒度近似——25ms bin 远小于我们关心的协同时间尺度，可接受。
    """
    if rng is None:
        rng = np.random.default_rng(RANDOM_STATE)
    n_bins = binned.shape[0]
    for _ in range(n_shifts):
        shifted = np.empty_like(binned)
        for j in range(binned.shape[1]):
            shift = rng.integers(1, n_bins)  # 不取 0，避免碰巧等于原序列
            shifted[:, j] = np.roll(binned[:, j], shift)
        yield shifted


# ============================================================
# 单 session 主流程
# ============================================================

def run_template_matching_single_session(session_id, structure=STRUCTURE,
                                         n_null_shifts=N_NULL_SHIFTS,
                                         verbose=True):
    """对单个 session 跑完 Step 1-3，返回结果字典（供画图和后续全队列汇总）。"""
    cache = load_session_cache(session_id)
    spike_times = cache["spike_times"]
    trials = cache["trials"]
    epochs = cache["epochs"]

    # 取该 session 目标脑区的神经元（unit_master_table 已按脑区/质量筛过）
    unit_master = pd.read_csv(OUTPUT_DIR / "unit_master_table.csv", index_col="unit_id")
    sess_units = unit_master[
        (unit_master["ecephys_session_id"] == session_id)
        & (unit_master["structure_acronym"] == structure)
    ]
    unit_ids = [u for u in sess_units.index.tolist() if u in spike_times]
    if verbose:
        print(f"[{session_id}] {structure} 神经元: {len(unit_ids)} 个")
    if len(unit_ids) < 10:
        raise ValueError(f"session {session_id} 的 {structure} 神经元太少，无法建群体向量")

    # ---- Step 1: 诱发模板 ----
    templates, image_names = build_evoked_templates(spike_times, unit_ids, trials)
    if verbose:
        print(f"[{session_id}] 模板: {len(image_names)} 张图 × {templates.shape[1]} 个神经元")

    # ---- Step 2: 灰屏滑窗 ----
    spont = get_spontaneous_windows(epochs)
    if len(spont) == 0:
        raise ValueError(f"session {session_id} 没有满足时长要求的灰屏段")
    # 用最长的那段灰屏（一般是 gray_screen_long，约 289 秒）
    row = spont.sort_values("duration", ascending=False).iloc[0]
    start, end = row["start_time"], row["end_time"]
    if verbose:
        print(f"[{session_id}] 灰屏段: {start:.1f}s - {end:.1f}s（{end - start:.0f} 秒）")

    win_bins = int(round(WINDOW_SIZE / WINDOW_STEP))
    binned, _ = bin_spontaneous_activity(spike_times, unit_ids, start, end)
    vectors = sliding_window_vectors(binned, win_bins)
    sims_real = cosine_sim_to_templates(vectors, templates)  # (n_windows, n_images)
    if verbose:
        print(f"[{session_id}] 滑窗: {vectors.shape[0]} 个（窗宽 {WINDOW_SIZE*1000:.0f}ms，"
              f"步长 {WINDOW_STEP*1000:.0f}ms）")

    # ---- Step 3: null ----
    rng = np.random.default_rng(RANDOM_STATE)
    null_max_sims_per_shift = []   # 每次平移得到一串窗口的最大相似度
    for shifted in circular_shift_null(binned, n_null_shifts, rng):
        v = sliding_window_vectors(shifted, win_bins)
        s = cosine_sim_to_templates(v, templates)
        null_max_sims_per_shift.append(s.max(axis=1))
    null_max_sims = np.concatenate(null_max_sims_per_shift)

    real_max_sims = sims_real.max(axis=1)   # 每个窗口"最像的模板"的相似度
    real_best_img = sims_real.argmax(axis=1)  # 每个窗口最像的是哪张图

    # 效应量 + 经验 p 值：真实分布的中位数 vs 各次 null 中位数的分布
    # （真实 > 全部 null 中位数 ≈ p < 1/(n_shifts+1)）
    real_median = np.median(real_max_sims)
    null_medians = np.array([np.median(x) for x in null_max_sims_per_shift])
    p_empirical = (np.sum(null_medians >= real_median) + 1) / (n_null_shifts + 1)
    if verbose:
        print(f"[{session_id}] 最大相似度中位数: 真实 {real_median:.4f} vs "
              f"null {null_medians.mean():.4f}±{null_medians.std():.4f}, "
              f"经验 p ≈ {p_empirical:.3f}")

    return dict(
        session_id=session_id,
        image_names=image_names,
        real_max_sims=real_max_sims,
        null_max_sims=null_max_sims,
        real_best_img=real_best_img,
        sims_real=sims_real,
        real_median=real_median,
        null_medians=null_medians,
        p_empirical=p_empirical,
        n_units=len(unit_ids),
    )


# ============================================================
# Step 4: 出图
# ============================================================

def plot_template_matching(result, save_path=None):
    """双面板图：
    左：真实 vs null 的"每窗口最大模板相似度"分布（直方图）。
        真实分布整体右移 = 灰屏状态确实更常游荡到模板附近。
    右：每个窗口最佳匹配图片的占比。若某几张图占比显著高于 1/8，
        说明灰屏状态对特定模板有偏好（全队列版里可看是否偏向熟悉图）。
    """
    real = result["real_max_sims"]
    null = result["null_max_sims"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    bins = np.linspace(0, 1, 51)
    axes[0].hist(null, bins=bins, density=True, alpha=0.6, color="gray",
                 label=f"null (circular shift x{len(result['null_medians'])})")
    axes[0].hist(real, bins=bins, density=True, alpha=0.6, color="C0",
                 label="real (spontaneous)")
    axes[0].axvline(result["real_median"], color="C0", linestyle="--", linewidth=1)
    axes[0].axvline(np.median(null), color="gray", linestyle="--", linewidth=1)
    axes[0].set_xlabel("max cosine similarity to any template (per window)")
    axes[0].set_ylabel("density")
    axes[0].set_title(f"session {result['session_id']} — spontaneous vs templates\n"
                      f"median: real {result['real_median']:.3f}, "
                      f"null {np.median(null):.3f}, empirical p ≈ {result['p_empirical']:.3f}")
    axes[0].legend()

    counts = np.bincount(result["real_best_img"],
                         minlength=len(result["image_names"]))
    frac = counts / counts.sum()
    axes[1].bar(range(len(frac)), frac)
    axes[1].axhline(1 / len(frac), color="gray", linestyle=":",
                    label="uniform (1/n_images)")
    axes[1].set_xticks(range(len(result["image_names"])))
    axes[1].set_xticklabels(result["image_names"], fontsize=6, rotation=45)
    axes[1].set_ylabel("fraction of windows best-matching each image")
    axes[1].set_title("which template does spontaneous activity visit most?")
    axes[1].legend()

    fig.tight_layout()
    if save_path is None:
        save_path = FIG_DIR / f"{result['session_id']}_template_matching.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"已保存: {save_path}")
    return save_path


# ============================================================
# 试点（小名单）汇总
# ============================================================

def run_pilot(pilot_sessions=PILOT_SESSIONS, n_null_shifts=N_NULL_SHIFTS):
    """对小名单里的每个 session 跑模板匹配，收集效应量，产出汇总 csv。

    每个 session 的效应量定义为：真实最大相似度中位数 − 各次 null 中位数的均值
    （effect_size > 0 表示灰屏状态偏向诱发模板）。
    同时保留经验 p 值（真实中位数超过多少个 null 中位数）。
    """
    rows = []
    results = {}
    for condition, sids in pilot_sessions.items():
        for sid in sids:
            print(f"\n===== {condition} session {sid} =====")
            res = run_template_matching_single_session(sid, n_null_shifts=n_null_shifts)
            plot_template_matching(res)
            results[sid] = res
            rows.append(dict(
                session_id=sid,
                experience_level=condition,
                n_units=res["n_units"],
                real_median=res["real_median"],
                null_median_mean=float(np.mean(res["null_medians"])),
                effect_size=res["real_median"] - float(np.mean(res["null_medians"])),
                p_empirical=res["p_empirical"],
            ))
    df = pd.DataFrame(rows)
    out_csv = FIG_DIR / "pilot_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\n试点汇总已保存: {out_csv}")
    return df


def plot_pilot_summary(df, save_path=None):
    """试点汇总图：Familiar vs Novel 的效应量分布（每点一个 session）。

    注意：每组只有 5 个 session，这张图只看方向性苗头，不做正式统计推断
    （正式检验要等全队列版，session 为统计单位、Wilcoxon）。
    """
    fig, ax = plt.subplots(figsize=(5.5, 5))
    colors = {"Familiar": "C0", "Novel": "C1"}
    for i, (cond, sub) in enumerate(df.groupby("experience_level")):
        x = np.full(len(sub), i) + np.linspace(-0.12, 0.12, len(sub))
        ax.scatter(x, sub["effect_size"], color=colors.get(cond, "gray"),
                   s=60, zorder=3, label=f"{cond} (n={len(sub)})")
        ax.hlines(sub["effect_size"].median(), i - 0.25, i + 0.25,
                  color=colors.get(cond, "gray"), linewidth=2)
    ax.axhline(0, color="gray", linestyle=":", linewidth=1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Familiar", "Novel"])
    ax.set_ylabel("effect size (real median − null median)")
    ax.set_title("template matching pilot: spontaneous → evoked bias\n"
                 "(each dot = one session; bar = group median)")
    ax.legend()
    fig.tight_layout()
    if save_path is None:
        save_path = FIG_DIR / "pilot_summary.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"已保存: {save_path}")
    return save_path


# ============================================================
# 全队列版（2026-10-14）：97 个 session，带两种混淆控制
# ============================================================
#
# 混淆控制 1【觉醒状态】：灰屏窗口里混着奔跑/觉醒波动。用 behavior.h5 的
#   running_speed 给每个滑窗打分，取"最安静的 50% 窗口"单独算一遍效应
#   （真实和 null 用同一套窗口 mask，比较才公平）。
# 混淆控制 2【神经元数量】：低维向量的余弦相似度天然偏高且噪声大。
#   做 matched-N 对照：每个 session 随机抽 N_MATCH 个神经元（重复
#   N_MATCH_REPEATS 次取平均），所有 session 在相同维度下比较。
#
# 统计纪律：session 为统计单位。组间比较用 Mann-Whitney U，
# 单组效应是否>0 用 Wilcoxon 符号秩。

N_MATCH = 20                # matched-N 对照：每 session 抽多少个神经元
N_MATCH_REPEATS = 10        # 重复抽样次数（结果取平均）
MATCH_NULL_SHIFTS = 100     # matched 对照每次抽样的 null 次数
                            # （单元子集维度小、计算便宜；加密到 100 使 p 分辨率达 0.01）

from scipy import stats as _stats


def _window_running_speeds(behavior, start, end, n_windows):
    """每个滑窗的平均奔跑速度。行为时间序列不规则采样，用线性插值到
    窗口中心时刻——作为分层控制足够精确（不做精确积分）。"""
    centers = start + (np.arange(n_windows) + 0.5 * (WINDOW_SIZE / WINDOW_STEP)) * WINDOW_STEP
    return np.interp(centers, behavior["running_timestamps"], behavior["running_speed"])


def _effect_from_sims(sims_real, null_sims_list, window_mask=None):
    """从相似度矩阵算效应量与经验 p。

    sims_real: (n_windows, n_images)；null_sims_list: 每次平移的 (n_windows, n_images)。
    window_mask: 可选的窗口布尔掩码（觉醒控制用），真实和 null 用同一个 mask。
    返回 (real_median, null_median_mean, p_empirical, effect_size)。
    """
    real_max = sims_real.max(axis=1)
    if window_mask is not None:
        real_max = real_max[window_mask]
    real_median = np.median(real_max)
    null_medians = []
    for s in null_sims_list:
        m = s.max(axis=1)
        if window_mask is not None:
            m = m[window_mask]
        null_medians.append(np.median(m))
    null_medians = np.array(null_medians)
    p = (np.sum(null_medians >= real_median) + 1) / (len(null_medians) + 1)
    return real_median, float(null_medians.mean()), float(p), float(real_median - null_medians.mean())


def analyze_session_full(session_id, n_null_shifts=N_NULL_SHIFTS, verbose=True):
    """单 session 的全队列版分析：主效应 + 觉醒控制 + matched-N 对照。

    计算安排（为效率做的设计）：bin 矩阵和模板只建一次；matched-N 通过
    "抽列"实现（binned/templates 都是 (…, n_units)，抽神经元=抽列），
    不需要重新读取数据。
    """
    cache = load_session_cache(session_id)
    spike_times, trials, epochs = cache["spike_times"], cache["trials"], cache["epochs"]

    unit_master = pd.read_csv(OUTPUT_DIR / "unit_master_table.csv", index_col="unit_id")
    sess_units = unit_master[
        (unit_master["ecephys_session_id"] == session_id)
        & (unit_master["structure_acronym"] == STRUCTURE)
    ]
    unit_ids = [u for u in sess_units.index.tolist() if u in spike_times]

    row = dict(session_id=session_id, n_units=len(unit_ids))
    if len(unit_ids) < 10:
        if verbose:
            print(f"[{session_id}] VISp 神经元不足({len(unit_ids)})，跳过")
        row.update(effect_size=np.nan, p_empirical=np.nan)
        return row

    templates, _ = build_evoked_templates(spike_times, unit_ids, trials)
    spont = get_spontaneous_windows(epochs)
    seg = spont.sort_values("duration", ascending=False).iloc[0]
    start, end = seg["start_time"], seg["end_time"]
    win_bins = int(round(WINDOW_SIZE / WINDOW_STEP))
    binned, _ = bin_spontaneous_activity(spike_times, unit_ids, start, end)
    vectors = sliding_window_vectors(binned, win_bins)

    rng = np.random.default_rng(RANDOM_STATE)
    sims_real = cosine_sim_to_templates(vectors, templates)
    # 平移矩阵只生成一次，真模板/假模板的 null 共用同一批平移（配对比较更干净）
    shifts = list(circular_shift_null(binned, n_null_shifts, rng))
    null_sims = [cosine_sim_to_templates(sliding_window_vectors(sh, win_bins), templates)
                 for sh in shifts]

    # ---- 主效应（全部灰屏窗口）----
    m, nm, p, eff = _effect_from_sims(sims_real, null_sims)
    row.update(real_median=m, null_median_mean=nm, p_empirical=p, effect_size=eff)

    # ---- 觉醒控制：最安静的 50% 窗口 ----
    behavior = cache.get("behavior")
    if behavior is not None and "running_speed" in behavior:
        speeds = _window_running_speeds(behavior, start, end, vectors.shape[0])
        quiet = speeds <= np.median(speeds)
        m, nm, p, eff = _effect_from_sims(sims_real, null_sims, window_mask=quiet)
        row.update(quiet_real_median=m, quiet_null_median=nm,
                   quiet_p=p, quiet_effect_size=eff,
                   frac_windows_quiet=float(quiet.mean()))
    else:
        row.update(quiet_effect_size=np.nan, quiet_p=np.nan)

    # ---- matched-N 对照：所有 session 在相同维度下比较 ----
    if len(unit_ids) >= N_MATCH:
        effs = []
        for rep in range(N_MATCH_REPEATS):
            idx = rng.choice(len(unit_ids), size=N_MATCH, replace=False)
            t_sub = templates[:, idx]
            v_sub = vectors[:, idx]
            s_real = cosine_sim_to_templates(v_sub, t_sub)
            nulls_sub = [cosine_sim_to_templates(
                sliding_window_vectors(sh, win_bins), t_sub)
                for sh in circular_shift_null(binned[:, idx], MATCH_NULL_SHIFTS, rng)]
            _, _, _, eff = _effect_from_sims(s_real, nulls_sub)
            effs.append(eff)
        row["matched_effect_size"] = float(np.mean(effs))
    else:
        row["matched_effect_size"] = np.nan

    # ---- 假模板阴性对照：随机方向"模板"不应有效应 ----
    # 用与真模板同维度、同数量的随机单位向量当模板。若真效应来自
    # "灰屏活动重回诱发模式"的特异性结构，假模板效应应≈0、p 应均匀分布；
    # 若假模板也"显著"，说明效应只是高维空间里任何向量都能匹配上的假象。
    fake_templates = rng.normal(size=templates.shape)
    fake_templates /= np.linalg.norm(fake_templates, axis=0, keepdims=True)
    fake_sims_real = cosine_sim_to_templates(vectors, fake_templates)
    fake_null_sims = [cosine_sim_to_templates(sliding_window_vectors(sh, win_bins),
                                              fake_templates)
                      for sh in shifts]
    m, nm, p, eff = _effect_from_sims(fake_sims_real, fake_null_sims)
    row.update(fake_real_median=m, fake_null_median=nm,
               fake_p=p, fake_effect_size=eff)

    if verbose:
        print(f"[{session_id}] n={len(unit_ids)}: effect={row['effect_size']:+.4f} "
              f"(p={row['p_empirical']:.3f}), quiet={row.get('quiet_effect_size', np.nan):+.4f}, "
              f"matched={row['matched_effect_size']:+.4f}, "
              f"fake={row['fake_effect_size']:+.4f} (p={row['fake_p']:.3f})")
    return row


def _run_tag():
    """产物时间戳标签：每次运行的输出文件名都带 tag，杜绝互相覆盖。"""
    from datetime import datetime
    return datetime.now().strftime("%Y%m%d_%H%M")


def run_full_cohort(n_null_shifts=N_NULL_SHIFTS):
    """对 manifest 里全部 session 跑全队列版分析，产出汇总 csv + 统计 + 四联图。"""
    tag = _run_tag()
    manifest = pd.read_csv(OUTPUT_DIR / "session_manifest.csv")
    manifest["gt"] = manifest["genotype"].map(
        lambda g: "wt" if g == "wt/wt" else ("Sst" if "Sst" in g else "Vip"))

    rows = []
    for _, r in manifest.iterrows():
        sid = r["ecephys_session_id"]
        row = analyze_session_full(sid, n_null_shifts=n_null_shifts)
        row["experience_level"] = r["experience_level"]
        row["genotype_group"] = r["gt"]
        rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = FIG_DIR / f"full_summary_{tag}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\n全队列汇总已保存: {out_csv}")

    _print_full_stats(df)
    plot_full_summary(df, save_path=FIG_DIR / f"full_summary_{tag}.png")
    return df


def _print_full_stats(df):
    """打印全队列统计：单组效应（Wilcoxon vs 0）+ 组间比较（MWU）+ 混淆检查。"""
    print("\n" + "=" * 60)
    print("全队列统计（session 为统计单位）")
    print("=" * 60)
    for col, label in [("effect_size", "主效应(全部窗口)"),
                       ("quiet_effect_size", "觉醒控制后"),
                       ("matched_effect_size", "matched-N 对照"),
                       ("fake_effect_size", "假模板阴性对照(应≈0)")]:
        print(f"\n--- {label} [{col}] ---")
        valid = df.dropna(subset=[col])
        for cond in ["Familiar", "Novel"]:
            sub = valid[valid["experience_level"] == cond][col]
            if len(sub) >= 5:
                w = _stats.wilcoxon(sub)
                print(f"  {cond:9s}: 中位 {sub.median():+.4f} (n={len(sub)}), "
                      f"Wilcoxon vs 0: p={w.pvalue:.4f}")
        fam = valid[valid["experience_level"] == "Familiar"][col]
        nov = valid[valid["experience_level"] == "Novel"][col]
        if len(fam) >= 5 and len(nov) >= 5:
            u = _stats.mannwhitneyu(fam, nov)
            print(f"  Fam vs Nov: MWU p={u.pvalue:.4f}")

    # 混淆检查 1：效应量 vs 神经元数量
    valid = df.dropna(subset=["effect_size"])
    rho, p = _stats.spearmanr(valid["n_units"], valid["effect_size"])
    print(f"\n效应量 vs n_units: Spearman rho={rho:+.3f}, p={p:.4f}"
          f"  （显著相关 = 维度混淆存在，以 matched-N 结果为准）")
    # 混淆检查 2：觉醒控制前后是否一致
    valid2 = df.dropna(subset=["quiet_effect_size"])
    rho, p = _stats.spearmanr(valid2["effect_size"], valid2["quiet_effect_size"])
    print(f"觉醒控制前后效应量一致性: Spearman rho={rho:+.3f}, p={p:.4f}")

    # 阴性对照判读：假模板"显著"的 session 比例应≈null 名义水平（~5%），
    # 且真效应应显著大于假效应（配对 Wilcoxon）
    valid3 = df.dropna(subset=["fake_effect_size", "fake_p"])
    frac_fake_sig = (valid3["fake_p"] < 0.05).mean()
    w = _stats.wilcoxon(valid3["effect_size"] - valid3["fake_effect_size"])
    print(f"\n假模板对照: p<0.05 的 session 比例 = {frac_fake_sig:.2f}（应≈0.05）")
    print(f"真效应 - 假效应 配对 Wilcoxon: p={w.pvalue:.4f}"
          f"  （显著 = 效应是对真诱发模板的特异性偏向）")


def plot_full_summary(df, save_path=None):
    """四联图：
    (a) 主效应 Fam/Novel 分布（点按基因型着色）
    (b) 效应量 vs n_units（维度混淆检查）
    (c) 觉醒控制前后对比（对角线=无影响）
    (d) matched-N 对照的 Fam/Novel 分布
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    gt_color = {"wt": "C0", "Sst": "C2", "Vip": "C3"}

    for ax, col, title in [(axes[0, 0], "effect_size", "(a) main effect"),
                           (axes[1, 1], "matched_effect_size", "(d) matched-N control")]:
        for i, cond in enumerate(["Familiar", "Novel"]):
            sub = df[df["experience_level"] == cond].dropna(subset=[col])
            for gt, sub2 in sub.groupby("genotype_group"):
                x = np.full(len(sub2), i) + np.linspace(-0.15, 0.15, len(sub2))
                ax.scatter(x, sub2[col], color=gt_color[gt], s=40, alpha=0.8,
                           label=gt if i == 0 else None)
            ax.hlines(sub[col].median(), i - 0.3, i + 0.3, color="black", linewidth=2)
        ax.axhline(0, color="gray", linestyle=":", linewidth=1)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Familiar", "Novel"])
        ax.set_ylabel("effect size"); ax.set_title(title)

    ax = axes[0, 1]
    for cond, marker in [("Familiar", "o"), ("Novel", "^")]:
        sub = df[df["experience_level"] == cond].dropna(subset=["effect_size"])
        ax.scatter(sub["n_units"], sub["effect_size"], marker=marker, alpha=0.7, label=cond)
    ax.axhline(0, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("n_units (VISp)"); ax.set_ylabel("effect size")
    ax.set_title("(b) dimensionality confound check"); ax.legend()

    ax = axes[1, 0]
    valid = df.dropna(subset=["quiet_effect_size"])
    ax.scatter(valid["effect_size"], valid["quiet_effect_size"], alpha=0.7)
    lim = [valid[["effect_size", "quiet_effect_size"]].min().min(),
           valid[["effect_size", "quiet_effect_size"]].max().max()]
    ax.plot(lim, lim, "k:", linewidth=1)
    ax.axhline(0, color="gray", linestyle=":", linewidth=1)
    ax.axvline(0, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("effect size (all windows)"); ax.set_ylabel("effect size (quiet 50%)")
    ax.set_title("(c) arousal control check")

    axes[0, 0].legend(title="genotype")
    fig.tight_layout()
    if save_path is None:
        save_path = FIG_DIR / "full_summary.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"已保存: {save_path}")
    return save_path


# ============================================================
# 内容分析（方案 A 第二步）：灰屏活动"偏向哪张图"
# ============================================================
# 上一阶段回答"灰屏活动离最近的模板有多近"（强度问题），结论是：
# 效应真实存在但不随经验变化。这一阶段换因变量：把每个窗口匹配到
# 具体某张图的模板上，问"偏向的【内容】是否有结构"——
#   1. 8 张图的偏向效应是否均匀？（dispersion 检验：某些图是否被
#      显著更多地"重访"）
#   2. 若 Familiar 的 8 张图是共享的训练图集，跨 session 看哪几张图
#      被重访得最多，是否仍有结构——这是"经验无关"负结果之后，
#      检验"内容层面是否藏着经验效应"的入口。
#
# 统计纪律（承袭上一阶段的方法论发现）：滑窗自相关使 per-session
# 经验 p 反保守，所以 per-session p_content 仅供参考，正式统计一律
# 用组水平 Wilcoxon（效应量中位数 vs 0，session 为统计单位）。

def analyze_session_content(session_id, n_null_shifts=N_NULL_SHIFTS, verbose=True):
    """单 session 的内容分析。

    返回 (row, per_image_rows)：
      row: session 级指标——content_dispersion（8 图偏向效应的离散度
           超出 null 基线多少）与参考性经验 p；
      per_image_rows: 每张图一行（image_name, 出现次数, 偏向效应）。
    """
    cache = load_session_cache(session_id)
    spike_times, trials, epochs = cache["spike_times"], cache["trials"], cache["epochs"]

    unit_master = pd.read_csv(OUTPUT_DIR / "unit_master_table.csv", index_col="unit_id")
    sess_units = unit_master[
        (unit_master["ecephys_session_id"] == session_id)
        & (unit_master["structure_acronym"] == STRUCTURE)
    ]
    unit_ids = [u for u in sess_units.index.tolist() if u in spike_times]

    row = dict(session_id=session_id, n_units=len(unit_ids))
    if len(unit_ids) < 10:
        if verbose:
            print(f"[{session_id}] VISp 神经元不足({len(unit_ids)})，跳过")
        row.update(content_dispersion=np.nan, p_content=np.nan)
        return row, []

    templates, image_names = build_evoked_templates(spike_times, unit_ids, trials)
    spont = get_spontaneous_windows(epochs)
    seg = spont.sort_values("duration", ascending=False).iloc[0]
    start, end = seg["start_time"], seg["end_time"]
    win_bins = int(round(WINDOW_SIZE / WINDOW_STEP))
    binned, _ = bin_spontaneous_activity(spike_times, unit_ids, start, end)
    vectors = sliding_window_vectors(binned, win_bins)

    rng = np.random.default_rng(RANDOM_STATE)
    sims_real = cosine_sim_to_templates(vectors, templates)
    null_sims = [cosine_sim_to_templates(sliding_window_vectors(sh, win_bins), templates)
                 for sh in circular_shift_null(binned, n_null_shifts, rng)]

    # 每张图的偏向效应 = 该图相似度的真实中位数 − null 中位数均值
    real_med = np.median(sims_real, axis=0)                            # (8,)
    null_med = np.array([np.median(s, axis=0) for s in null_sims])     # (n_shifts, 8)
    effect_profile = real_med - null_med.mean(axis=0)                  # (8,)

    # 内容结构 = 8 图效应的离散度（std）。null 基线：把每次平移当作
    # "伪真实"，算它的中位数剖面相对其余平移均值的离散度——
    # 若真实离散度显著超过这批伪离散度，说明某些图被特异性重访。
    dispersion_real = float(effect_profile.std())
    null_disps = np.array([
        (null_med[i] - np.delete(null_med, i, axis=0).mean(axis=0)).std()
        for i in range(len(null_sims))
    ])
    content_effect = float(dispersion_real - null_disps.mean())
    p_content = float((np.sum(null_disps >= dispersion_real) + 1) / (len(null_disps) + 1))
    row.update(content_dispersion=content_effect, p_content=p_content,
               dispersion_real=dispersion_real,
               dispersion_null_mean=float(null_disps.mean()))

    # 每张图的出现次数（用于检验"重访多的是不是见得多的图"）
    freq = trials[trials["image_name"].isin(image_names)]["image_name"].value_counts()
    per_image_rows = []
    for j, name in enumerate(image_names):
        per_image_rows.append(dict(session_id=session_id, image_name=name,
                                   image_index=j, freq=int(freq.get(name, 0)),
                                   bias_effect=float(effect_profile[j])))

    if verbose:
        print(f"[{session_id}] n={len(unit_ids)}: content={content_effect:+.4f} "
              f"(p={p_content:.3f}, 仅供参考)")
    return row, per_image_rows


def run_content_cohort(n_null_shifts=N_NULL_SHIFTS):
    """全队列内容分析：session 级汇总 csv + 图级长表 csv + 统计打印。"""
    tag = _run_tag()
    manifest = pd.read_csv(OUTPUT_DIR / "session_manifest.csv")

    rows, img_rows = [], []
    for _, r in manifest.iterrows():
        sid = r["ecephys_session_id"]
        row, per_img = analyze_session_content(sid, n_null_shifts=n_null_shifts)
        row["experience_level"] = r["experience_level"]
        for d in per_img:
            d["experience_level"] = r["experience_level"]
        rows.append(row)
        img_rows.extend(per_img)

    df = pd.DataFrame(rows)
    df_img = pd.DataFrame(img_rows)
    out_csv = FIG_DIR / f"content_summary_{tag}.csv"
    out_img_csv = FIG_DIR / f"content_per_image_{tag}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    df_img.to_csv(out_img_csv, index=False)
    print(f"\nsession 级汇总: {out_csv}\n图级长表: {out_img_csv}")

    _print_content_stats(df, df_img)
    return df, df_img


def _print_content_stats(df, df_img):
    """内容分析的组水平统计（session 为统计单位，与主分析同一纪律）。"""
    print("\n" + "=" * 60)
    print("内容分析统计：灰屏偏向的【内容结构】是否存在")
    print("=" * 60)
    valid = df.dropna(subset=["content_dispersion"])
    for cond in ["Familiar", "Novel"]:
        sub = valid[valid["experience_level"] == cond]["content_dispersion"]
        if len(sub) >= 5:
            w = _stats.wilcoxon(sub)
            print(f"  {cond:9s}: 离散度效应中位 {sub.median():+.4f} (n={len(sub)}), "
                  f"Wilcoxon vs 0: p={w.pvalue:.4f}")
    fam = valid[valid["experience_level"] == "Familiar"]["content_dispersion"]
    nov = valid[valid["experience_level"] == "Novel"]["content_dispersion"]
    if len(fam) >= 5 and len(nov) >= 5:
        u = _stats.mannwhitneyu(fam, nov)
        print(f"  Fam vs Nov: MWU p={u.pvalue:.4f}")

    # Familiar 共享训练图集：跨 session 看每张图平均被偏向多少
    fam_img = df_img[df_img["experience_level"] == "Familiar"]
    if not fam_img.empty:
        print("\nFamiliar 各图平均偏向效应（跨 session 均值±SEM，按均值排序）:")
        g = fam_img.groupby("image_name")["bias_effect"]
        table = pd.DataFrame({"mean": g.mean(), "sem": g.sem(), "n": g.size()})
        print(table.sort_values("mean", ascending=False).to_string(
            float_format=lambda x: f"{x:+.4f}" if abs(x) < 1 else f"{x:.0f}"))
        # 图间差异是否显著（Kruskal，session 内为重复测量，此处作探索性参考）
        piv = fam_img.pivot_table(index="session_id", columns="image_name",
                                  values="bias_effect")
        if piv.shape[1] >= 3:
            kw = _stats.kruskal(*[piv[c].dropna() for c in piv.columns])
            print(f"  图间差异 Kruskal-Wallis: p={kw.pvalue:.4f}（探索性）")


# ============================================================
# 入口
# ============================================================

if __name__ == "__main__":
    # 单 session 调试（已完成验证：1044385384，p<0.01）：
    # res = run_template_matching_single_session(SESSION_ID)
    # plot_template_matching(res)

    # 小名单试点（已完成：job 45008，7/10 显著，组间无差异苗头）：
    # df = run_pilot()
    # plot_pilot_summary(df)

    # 全队列强度版（已完成：job 45023，双重对照确认效应真实、经验无关）：
    # df = run_full_cohort()

    # 全队列内容版：灰屏偏向"哪张图"是否有结构：
    df, df_img = run_content_cohort()
