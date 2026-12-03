"""
vbn_extraction.py
==================

VBN (Visual Behavior Neuropixels) 数据提取与本地缓存 pipeline。

从本地磁盘上的 VBN 原始数据（project_metadata 的 csv + 每个 session 的 .nwb 文件）
里按条件筛选 session，提取神经元元数据、trial 信息、spike times 和行为学时间序列，
缓存成 csv/h5，供后续分析脚本（test1.py ~ test4.py）直接读取，不需要每次重新解析 NWB。

--------------------------------------------------------------------
使用前必须确认/修改的地方
--------------------------------------------------------------------
1. 服务器路径（下方 PART 0）：CACHE_ROOT 指向 /data2 上的 VBN 只读缓存，
   OUTPUT_DIR 指向 /data2/lishuhua 下的可写输出目录，均已按本服务器配好，
   一般无需再改。
2. CONFIG 字典（下方 PART 0）：控制提取哪些 session / 哪些脑区 / 用什么质量阈值。
   - manual_session_ids：留 None 走自动筛选；填一个 session_id 列表则只提取这几个，
     调试或算力有限时用。
   - genotypes / experience_levels / required_structures / n_sessions_per_group：
     自动筛选模式下的分组条件和每组数量。
3. 依赖：需要能正常 import allensdk（用到 BehaviorEcephysSession.from_nwb_path）。

--------------------------------------------------------------------
运行方式
--------------------------------------------------------------------
    python vbn_extraction.py

会在 OUTPUT_DIR 下生成：
    session_manifest.csv       所有提取成功的 session 的元信息
    unit_master_table.csv      所有 session、所有神经元的元数据大表
    session_cache/
        {session_id}_spikes.h5      每个神经元的原始 spike times（未分 bin）
        {session_id}_trials.csv     增强过的 trial 表（change/novel/前一图像/行为学结果）
        {session_id}_behavior.h5    running speed / pupil / lick 时间序列
        {session_id}_epochs.csv     各 epoch（active/passive/spontaneous 等）的起止时间

中途中断可以直接重新运行：已经提取过的 session 会被跳过（见 CONFIG["skip_already_extracted"]）。

文件末尾 "PART F: 通用分析工具函数" 是配套的数据读取/分析辅助函数，
下游脚本通过 `from vbn_extraction import ...` 直接复用。
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import h5py
from tqdm import tqdm
from scipy.stats import spearmanr

from allensdk.brain_observatory.ecephys.behavior_ecephys_session import (
    BehaviorEcephysSession,
)
# 本地缓存根目录下虽然有官方 manifest 文件
# (visual-behavior_neuropixels_project_manifest_v0.5.0.json)，但仍不走
# VisualBehaviorNeuropixelsProjectCache：那个 cache 是为 S3/本地结构化缓存
# 设计的，会校验整套目录布局，而这里只需要读 project_metadata 下的 csv
# （它们本来就是该 cache 对象背后查询用的原始表）+ 直接从 nwb 打开 session。
# 下面 PART A 的 LocalVBNCache 把这套逻辑包成跟官方 cache 同名的方法，
# 其余代码不用因此改动。

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================
# PART 0: 全局配置
#
# 所有"要提取哪些session / 哪些脑区 / 用多宽的窗口"这类决策都集中在这里，
# 之后如果想换分析对象，只改这一块，不用动下面的函数逻辑。
# ============================================================

# ------------------------------------------------------------
# 服务器路径配置：
#   CACHE_ROOT —— /data2 上的 VBN 原始数据缓存根（只读，禁止写入）
#   OUTPUT_DIR —— /data2/lishuhua 下的提取结果输出根（可写）
# ------------------------------------------------------------
# TODO(集群迁移): 新集群 /data2 上暂无此数据；原数据仍在 cccl1:/local_data2/guozhang/DATA/allen_vbn_cache，
# 待管理员迁移到共享目录后更新 CACHE_ROOT。
CACHE_ROOT = Path("/data2/guozhang/DATA/allen_vbn_cache")

CACHE_DIR = CACHE_ROOT   # 原始S3/NWB数据 (只读，不要在这里写东西)
OUTPUT_DIR = Path("/data2/lishuhua/vbn_output")  # 提取结果 (csv/h5/图都存这里，体积会比较大)
SESSION_CACHE_DIR = OUTPUT_DIR / "session_cache"

VERSION_DIR = CACHE_DIR / "visual-behavior-neuropixels-0.5.0"
METADATA_DIR = VERSION_DIR / "project_metadata"       # 5个csv在这里
RAW_SESSIONS_DIR = VERSION_DIR / "behavior_ecephys_sessions"  # 每个session一个文件夹，里面是.nwb

CONFIG = dict(
    # ---- session筛选条件：两种互斥的选法，任选其一 ----
    # 方式1【调试/算力有限时用】：手动精确指定要提取哪几个 ecephys_session_id。
    #   填了这个字段之后，下面的 genotypes / experience_levels / n_sessions_per_group
    #   全部失效，只会提取列表里这几个session。默认None=不使用手动模式。
    #   用法示例: manual_session_ids=[1052533639, 1052374549]
    manual_session_ids=None,

    # 方式2【自动批量选 —— 现在硬盘装了全量数据，切到这个模式扩大样本量】：
    genotypes=None,               # None = 不筛基因型（wt/wt + Sst-Cre + Vip-Cre 全要，
                                  # 数据集里只有这三种）。想退回纯 wt/wt 就填 ["wt/wt"]。
                                  # 注意：Cre 系是为 opto-tagging 准备的转基因鼠，混入后
                                  # 队列定义改变，分析时建议按 genotype 分层核对
    experience_levels=["Familiar", "Novel"], 
    required_structures=["VISp"],          
    optional_structures=["VISl", "VISal", "VISrl", "VISam", "VISpm", "LP", "LGd"],  # 高级视皮层，供跨脑区分析
    n_sessions_per_group=40,      # 每个(基因型×经验)组凑够这个数就停。
                                  # 理论池最大的一组也只有30个(Sst-Cre×Familiar)，
                                  # 设40=不设限，本地候选全都要
    require_local_nwb=True,      # True: 只从硬盘上已下载nwb文件的session里选；
                                  # False: 不管下载状态，纯按元信息选

    # ---- 神经元质量筛选（和老师代码一致）----
    min_snr=1.0,
    max_isi_violations=1.0,
    quality="good",

    # ---- waveform分类阈值：只作为可选参考信息保留，不用来过滤/分组 ----
    # (VBN官方没有开源的opto-tagging细胞分型文件，不做SST/VIP/PV细分；
    #  统一当作一个整体的皮层兴奋性为主群体"Exc"来分析)
    fs_waveform_duration_thresh=0.4,  # ms, < 此值waveform偏窄(仅记录，不筛选)

    # ---- trial对齐窗口：故意留宽，后续可以在这个范围内任意切小窗口 ----
    trial_window=(-0.5, 1.0),    # 相对flash onset的[开始, 结束]，单位秒
                                  # 这样既能看 baseline(负的部分)，
                                  # 又能覆盖250ms刺激+后续delay

    # ---- spontaneous期识别 ----
    min_spontaneous_duration=60.0,  # 秒，短于这个不算"可用的自发活动段"
)

CONFIG["all_structures"] = CONFIG["required_structures"] + CONFIG["optional_structures"]

# 手动模式开关：n=14 对表阶段的名单留档（如要精确复现 n=14 那轮结果，
# 取消注释下面这块即可，自动筛选会被整个旁路）。
# 当前阶段（扩样验证）走自动模式：wt/wt × Familiar/Novel × 有VISp × 本地已下载，
# 按 mouse_id 去重、组内按 unit_count 从多到少，配额 25/组 > 候选池上限，
# 实际拿到的是本地全部 wt/wt session（含已提取的 n=14 和冒烟的 1044385384，
# 它们靠 skip_already_extracted 秒过并计入新 manifest）。
# CONFIG["manual_session_ids"] = [
#     # Familiar (7)
#     1119946360, 1099598937, 1065449881, 1055221968,
#     1067588044, 1062755779, 1081090969,
#     # Novel (7)
#     1120251466, 1104297538, 1081431006, 1044594870,
#     1065908084, 1117148442, 1109889304,
# ]

# 断点续跑：重新运行时默认跳过已经成功提取过的session（判断标准是
# SESSION_CACHE_DIR下是否已有对应的_spikes.h5）。想强制全部重跑改成False。
CONFIG["skip_already_extracted"] = True

CONFIG["extract_all_structures"] = True   # True的话，忽略optional_structures的
                                            # 手动列表，改成提取这批session里
                                            # 实际记录到的全部脑区
CONFIG["extract_lfp"] = False               
CONFIG["lfp_window"] = (-1.0, 1.5)          # 复刻论文Fig3B需要覆盖
                                            # pre-omission到post-omission
CONFIG["lfp_target_structures"] = ["VISp", "VISl", "VISal",
                                    "VISrl", "VISpm", "VISam"]  # 只提取这几个
                                            # 脑区的LFP channel，不是全部，
                                            # 否则数据量会非常大

# 提前校验路径，避免数据盘没挂好时在后面某个随机的文件读取步骤才报错。
# 只做下游分析时（基于已有 session_cache）不依赖原始数据，因此不在 import 时
# 强制校验，改为在真正执行提取（__main__）时调用。
def require_cache_dirs():
    if not CACHE_ROOT.exists():
        raise FileNotFoundError(
            f"找不到 {CACHE_ROOT} —— /data2 上的 VBN 缓存目录不可达，"
            f"确认数据盘已挂载、路径属主是 guozhang。"
        )
    if not CACHE_DIR.exists():
        raise FileNotFoundError(
            f"找不到原始数据目录 {CACHE_DIR}。检查 allen_vbn_cache 这一层目录名是否正确。"
        )
    if not METADATA_DIR.exists() or not RAW_SESSIONS_DIR.exists():
        raise FileNotFoundError(
            f"路径基本对，但下面这两层没找到：\n"
            f"  {METADATA_DIR} (存在: {METADATA_DIR.exists()})\n"
            f"  {RAW_SESSIONS_DIR} (存在: {RAW_SESSIONS_DIR.exists()})\n"
            f"  用 ls 确认版本目录名是否还是 visual-behavior-neuropixels-0.5.0。"
        )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SESSION_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# PART A: 连接cache，筛选session，生成 session_manifest
# ============================================================

class LocalVBNCache:
    """替代官方 VisualBehaviorNeuropixelsProjectCache。

    本地数据没有 manifest 文件，AllenSDK 的 cache.from_s3_cache() 连不上；
    project_metadata 下的 csv 本来就是该 cache 对象查询用的原始数据表，这里
    直接读 csv，拼出同名的接口（get_ecephys_session_table / get_channel_table /
    get_unit_table / get_ecephys_session），下游函数照常调用，行为一致。
    """

    def __init__(self, metadata_dir: Path, sessions_dir: Path):
        self.metadata_dir = metadata_dir
        self.sessions_dir = sessions_dir
        self._ecephys_session_table = None
        self._channel_table = None
        self._unit_table = None

    def get_ecephys_session_table(self):
        if self._ecephys_session_table is None:
            df = pd.read_csv(self.metadata_dir / "ecephys_sessions.csv")
            self._ecephys_session_table = df.set_index("ecephys_session_id")
        return self._ecephys_session_table

    def get_channel_table(self):
        if self._channel_table is None:
            self._channel_table = pd.read_csv(self.metadata_dir / "channels.csv")
        return self._channel_table

    def get_unit_table(self):
        if self._unit_table is None:
            df = pd.read_csv(self.metadata_dir / "units.csv")
            self._unit_table = df.set_index("unit_id")
        return self._unit_table

    def get_ecephys_session(self, ecephys_session_id):
        """对应原来cache.get_ecephys_session()，直接从本地nwb文件读，
        不走网络/manifest。文件名格式是诊断脚本确认过的
        ecephys_session_{id}.nwb。"""
        session_dir = self.sessions_dir / str(ecephys_session_id)
        nwb_path = session_dir / f"ecephys_session_{ecephys_session_id}.nwb"
        if not nwb_path.exists():
            # 防御性兜底：万一文件夹里只有一个.nwb但命名跟预期不完全一样
            candidates = list(session_dir.glob("*.nwb")) if session_dir.exists() else []
            if len(candidates) == 1:
                nwb_path = candidates[0]
            else:
                raise FileNotFoundError(
                    f"找不到session {ecephys_session_id} 的nwb文件 "
                    f"(期望路径: {nwb_path})，这个session可能没下载完整。"
                )
        return BehaviorEcephysSession.from_nwb_path(str(nwb_path))


def get_cache():
    return LocalVBNCache(METADATA_DIR, RAW_SESSIONS_DIR)


def _has_local_nwb(ecephys_session_id, sessions_dir=None):
    """检查某个session的nwb文件是否真的在硬盘上，而不是只存在于
    project_metadata的表里(表里是全项目所有session的元信息，跟本地
    实际下载了哪些是两码事)。"""
    sessions_dir = sessions_dir or RAW_SESSIONS_DIR
    session_dir = sessions_dir / str(ecephys_session_id)
    if not session_dir.exists():
        return False
    expected = session_dir / f"ecephys_session_{ecephys_session_id}.nwb"
    if expected.exists():
        return True
    return len(list(session_dir.glob("*.nwb"))) > 0


def select_sessions(cache, config=CONFIG):
    """
    两种模式：
    - 手动模式 (config["manual_session_ids"] 不是 None)：
        直接按给定的session_id列表取，不做任何自动筛选。适合算力有限时
        精确控制只跑2个、3个session来调试代码/画图逻辑。
    - 自动模式：按 genotype × experience_level 分组，返回所有满足条件
        (且本地有nwb文件)的候选session，按unit_count从多到少排序。

        返回的是全部候选，不截断到n_sessions_per_group——因为只有真正
        尝试读取之后才知道一个session能不能用，"每组凑够目标数量就停"
        这个配额逻辑放在 run_extraction_pipeline() 里做，选中的session
        读取失败时可以自动换下一个候选补上。
    """
    session_table = cache.get_ecephys_session_table()
    channel_table = cache.get_channel_table()

    # 找到每个session记录到了哪些脑区（两种模式都要用，用于打印/校验）
    sess_structures = (
        channel_table.groupby("ecephys_session_id")["structure_acronym"]
        .apply(lambda s: set(s.dropna().unique()))
    )
    session_table = session_table.copy()
    session_table["structures_recorded"] = session_table.index.map(
        lambda sid: sess_structures.get(sid, set())
    )

    # ---- 手动模式 ----
    if config.get("manual_session_ids"):
        missing = [sid for sid in config["manual_session_ids"] if sid not in session_table.index]
        if missing:
            warnings.warn(f"manual_session_ids里这些session在manifest中不存在，将被忽略: {missing}")
        selected = session_table.loc[
            [sid for sid in config["manual_session_ids"] if sid in session_table.index]
        ]
        print(f"[select_sessions] 手动模式，共选中 {len(selected)} 个session: "
              f"{selected.index.tolist()}")
        return selected

    # ---- 自动模式 ----
    # 必须包含 required_structures 里的所有脑区
    required = set(config["required_structures"])
    has_required = session_table["structures_recorded"].apply(
        lambda s: required.issubset(s)
    )
    session_table = session_table[has_required]

    if config["genotypes"] is not None:
        session_table = session_table[session_table["genotype"].isin(config["genotypes"])]

    session_table = session_table[session_table["experience_level"].isin(config["experience_levels"])]

    # 先打印一下"纯按元信息筛选，理论上有多少个"，方便区分是数据集本身
    # 没这么多，还是硬盘没下载全。
    group_cols = ["genotype", "experience_level"]
    theoretical_dedup = session_table.drop_duplicates(subset=["mouse_id"] + group_cols)
    print(f"[select_sessions] 按筛选条件(genotype/experience_level/结构)，"
          f"不考虑硬盘下载状态，理论上一共有 {len(theoretical_dedup)} 个可用session：")
    print(theoretical_dedup.groupby(group_cols).size())

    if config.get("require_local_nwb", True):
        has_local = session_table.index.to_series().apply(_has_local_nwb)
        n_missing = (~has_local).sum()
        if n_missing > 0:
            print(f"[select_sessions] 其中有 {n_missing} 个session在硬盘上找不到nwb文件"
                  f"(可能没下载完整)，自动模式默认会跳过这些，只从已下载的里面选。"
                  f"想改成不管下载状态、纯按元信息选，把CONFIG['require_local_nwb']设成False。")
        session_table = session_table[has_local]

    # 每组内部按unit_count从多到少排序，这样run_extraction_pipeline()按顺序
    # 尝试时优先用神经元更多的session，读取失败就自动换下一个候选。
    candidate_rows = []
    for _, grp in session_table.groupby(group_cols):
        grp_dedup = grp.drop_duplicates(subset="mouse_id")
        if "unit_count" in grp_dedup.columns:
            grp_dedup = grp_dedup.sort_values("unit_count", ascending=False)
        candidate_rows.append(grp_dedup)
    candidates = pd.concat(candidate_rows) if candidate_rows else session_table.iloc[0:0]

    print(f"[select_sessions] 自动模式，(已下载的)候选池共 {len(candidates)} 个session"
          f"，目标是每组凑够 {config['n_sessions_per_group']} 个成功提取的：")
    print(candidates.groupby(group_cols).size())
    return candidates


def build_session_manifest(selected_sessions):
    manifest = selected_sessions.copy()
    manifest["structures_recorded"] = manifest["structures_recorded"].apply(
        lambda s: json.dumps(sorted(s))
    )
    manifest = manifest.reset_index()  # ecephys_session_id 变成一列
    manifest_path = OUTPUT_DIR / "session_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    print(f"[build_session_manifest] 已保存: {manifest_path}")
    return manifest


# ============================================================
# PART B: 单个session的神经元元数据表（含真实层信息 + 细胞类型判定）
# ============================================================

def classify_waveform(waveform_duration, thresh=CONFIG["fs_waveform_duration_thresh"]):
    """RS(宽波形) vs FS(窄波形)，纯粹作为参考信息保留在表里，
    【不用来过滤或分组】——因为VBN没有开源的opto-tagging真值来验证这个分类准不准，
    直接拿它当作PV/SST的代理指标不够可靠。默认分析把所有合格皮层神经元
    当作一个整体的兴奋性为主群体("Exc")处理，见 CONFIG 里的说明。"""
    if pd.isna(waveform_duration):
        return "Unknown"
    return "FS" if waveform_duration < thresh else "RS"


def build_unit_table_for_session(cache, ecephys_session_id, session_meta_row, config=CONFIG):
    """从 cache.get_unit_table() 里筛选出这个session、在目标脑区、质量合格的神经元。

    重要更正：经查VBN官方文档 (allenswdb VBN-Dataset页面) 逐列核对，units_table
    官方只有这35列，【没有】cortical_layer/layer字段——这不是版本问题，是VBN数据集
    本身就没有提供官方层信息 (这一点和老师README.md里另一个数据集"Visual Coding
    Neuropixels"不同，那个数据集额外整合了neuropixels_platform_paper仓库的层信息)。
    所以这里不再假装有层信息，而是老老实实保留 dorsal_ventral_ccf_coordinate 等
    CCF坐标供你以后如果想做"深度"而非"层"的分析时使用。
    """
    unit_table = cache.get_unit_table()

    units = unit_table[unit_table["ecephys_session_id"] == ecephys_session_id].copy()
    units = units[units["structure_acronym"].isin(config["all_structures"])]
    units = units[
        (units["quality"] == config["quality"])
        & (units["snr"] > config["min_snr"])
        & (units["isi_violations"] < config["max_isi_violations"])
    ]

    if len(units) == 0:
        return units

    # 把session级别的元信息(genotype, experience_level, mouse_id...)一起带上，方便后续筛选/画图
    for col in ["genotype", "experience_level", "mouse_id", "sex", "age_in_days",
                "prior_exposures_to_image_set", "session_type"]:
        if col in session_meta_row.index:
            units[col] = session_meta_row[col]

    # ---- 统一标注为Exc群体；waveform只作参考，不做细分 ----
    units["cell_type"] = "Exc"
    units["waveform_class"] = units["waveform_duration"].apply(classify_waveform)

    keep_cols = [c for c in [
        "ecephys_session_id", "ecephys_probe_id", "ecephys_channel_id",
        "structure_acronym", "structure_id",
        "anterior_posterior_ccf_coordinate", "dorsal_ventral_ccf_coordinate",
        "left_right_ccf_coordinate", "probe_horizontal_position", "probe_vertical_position",
        "snr", "firing_rate", "isi_violations", "presence_ratio", "amplitude_cutoff", "quality",
        "d_prime", "isolation_distance", "l_ratio", "cumulative_drift", "max_drift",
        "amplitude", "waveform_duration", "waveform_halfwidth", "PT_ratio", "waveform_class",
        "cell_type",
        "genotype", "experience_level", "mouse_id", "sex", "age_in_days",
        "prior_exposures_to_image_set", "session_type",
    ] if c in units.columns]

    units = units[keep_cols]
    units.index.name = "unit_id"
    return units


# ============================================================
# PART C: 增强版trial表 (change/novel/前一图像/主动被动block/行为学结果)
# ============================================================

def _stim_end_col(stim_df):
    """VBN不同版本的stimulus_presentations表，结束时间这一列可能叫
    'stop_time'也可能叫'end_time'，这里自动探测，避免因为字段命名不一致
    到处报KeyError。找不到就抛出明确的错误提示，而不是静默出错。"""
    for cand in ["stop_time", "end_time"]:
        if cand in stim_df.columns:
            return cand
    raise KeyError(
        f"stimulus_presentations表既没有'stop_time'也没有'end_time'列，"
        f"实际列名为: {stim_df.columns.tolist()}"
    )


def build_enhanced_trial_table(session):
    """
    直接使用 stimulus_presentations 自带的 is_change / is_image_novel / is_sham_change
    等字段。行为学结果(hit/miss/false_alarm/correct_reject, reward等)通过官方文档
    明确说明的 trials_id 字段【精确join】回 session.trials，而不是按时间近似匹配——
    这样更准确，也不依赖trials表里某个特定的时间列是否存在。

    (根据 allenswdb VBN-SessionData 文档核实: trials_id 是"stimulus_presentations
    表里这次flash对应behavior trials表的第几行"，官方推荐用它来join两张表；
    这个字段只在 block 0 change-detection 和 block 5 passive-replay 里有意义，
    其它block(gray screen / RF mapping / full-field flash)该列为NaN，属正常现象)
    """
    stim = session.stimulus_presentations.copy()

    # 前一张图像名 (在同一个 stimulus_block 内部才有意义，跨block设为NaN)
    stim["previous_image_name"] = stim.groupby("stimulus_block")["image_name"].shift(1)

    # 防御性检查：这些都是文档里确认存在的列，但以防万一SDK版本有出入
    for col in ["is_change", "is_image_novel", "omitted", "active", "is_sham_change",
                "rewarded", "trials_id"]:
        if col not in stim.columns:
            stim[col] = np.nan

    # ---- 用 trials_id 精确join行为学结果 ----
    try:
        trials = session.trials.copy()
        # 官方文档确认的trials表字段 (2024版allenswdb VBN-SessionData页核实过)：
        # start_time, stop_time, initial_image_name, change_image_name, is_change,
        # change_time_no_display_delay, go, catch, lick_times, response_time,
        # reward_time, reward_volume, hit, false_alarm, miss, correct_reject,
        # aborted, auto_rewarded, change_frame, trial_length
        behavior_cols = [c for c in [
            "hit", "miss", "false_alarm", "correct_reject", "aborted", "auto_rewarded",
            "go", "catch", "reward_time", "reward_volume", "response_time",
            "change_time_no_display_delay", "trial_length",
        ] if c in trials.columns]

        trials_indexed = trials[behavior_cols].copy()
        trials_indexed.index.name = "trials_id"  # session.trials本身就是以trials_id为索引

        stim = stim.join(trials_indexed.add_prefix("trial_"), on="trials_id")
    except Exception as e:
        print(f"  [警告] 合并behavior trial表失败 ({e})，将只保留stimulus_presentations本身的信息")
        print(f"         诊断: session.trials实际列名 = "
              f"{session.trials.columns.tolist() if hasattr(session, 'trials') else '无法获取trials表'}")

    # ---- 合并running speed (该flash期间的平均速度) ----
    try:
        running = session.running_speed
        run_times = running["timestamps"].values
        run_speed = running["speed"].values
        end_col = _stim_end_col(stim)

        def mean_speed_in_window(row):
            mask = (run_times >= row["start_time"]) & (run_times < row[end_col])
            if mask.sum() == 0:
                return np.nan
            return np.nanmean(run_speed[mask])

        stim["mean_running_speed"] = stim.apply(mean_speed_in_window, axis=1)
    except Exception as e:
        print(f"  [提示] 无running speed数据或合并失败 ({e})")
        stim["mean_running_speed"] = np.nan

    stim.index.name = "stimulus_presentation_id"
    return stim

def get_all_available_structures(cache, session_ids, exclude=("grey", "root")):
    """复用你select_sessions()里已经在用的channel_table，扫描给定session列表
    实际记录到的全部脑区acronym。exclude里的'grey'/'root'是CCF配准失败或
    落在未标注区域时的占位标签，不是真正的脑区，排除掉。"""
    channel_table = cache.get_channel_table()
    sub = channel_table[channel_table["ecephys_session_id"].isin(session_ids)]
    found = sorted(sub["structure_acronym"].dropna().unique().tolist())
    return [s for s in found if s not in exclude]

def cache_lfp_around_omissions(session, ecephys_session_id, trials, config):
    """提取这个session里、围绕每个omission事件的LFP片段(只提取
    config['lfp_target_structures']指定脑区的channel，且只提取
    config['lfp_window']这个窗口，不是整段session的连续LFP——LFP数据量
    远大于spike times，全量提取不现实)。

    存成 {session_id}_lfp_omission.npz，key格式是 "ch{channel_id}_{structure}"，
    跟 vbn_fig3_reproduction.py 里 load_lfp_windows() 读取时用的key格式一致。

    注意：默认关闭(CONFIG["extract_lfp"]=False)。session.get_probes()/
    session.get_lfp() 原本依赖cache对象的manifest去定位每个probe的LFP
    nwb文件路径，但本地这份数据没有manifest，session是直接从主nwb文件
    (ecephys_session_{id}.nwb)读出来的——如果该文件没打包LFP数据，这个
    函数会报错或拿不到数据。需要LFP的话，先确认硬盘上是否有单独下载的
    probe级LFP nwb文件，再启用这部分。
    """
    if "omitted" not in trials.columns:
        print("  [提示] trials表没有omitted列，跳过LFP提取")
        return

    omission_starts = trials.loc[trials["omitted"].fillna(False).astype(bool), "start_time"].values
    if len(omission_starts) == 0:
        print("  [提示] 这个session没有omission事件，跳过LFP提取")
        return

    try:
        probes = session.get_probes() if hasattr(session, "get_probes") else session.probes
    except Exception as e:
        print(f"  [警告] 无法获取probe列表，跳过LFP提取 ({e})")
        return

    channel_table = None
    try:
        channel_table = session.get_channels() if hasattr(session, "get_channels") else session.channels
    except Exception as e:
        print(f"  [警告] 无法获取channel表，跳过LFP提取 ({e})")
        return

    window = config["lfp_window"]
    target_structures = set(config["lfp_target_structures"])
    n_bins = None
    saved_arrays = {}

    for probe_id in probes.index.tolist():
        try:
            lfp = session.get_lfp(probe_id)  # xarray, dims (time, channel)
        except Exception as e:
            print(f"  [警告] probe {probe_id} 的LFP获取失败，跳过这根probe ({e})")
            continue

        fs = 1.0 / np.median(np.diff(lfp["time"].values))
        if n_bins is None:
            n_bins = int(round((window[1] - window[0]) * fs))

        probe_channels = channel_table[channel_table["ecephys_probe_id"] == probe_id]
        probe_channels = probe_channels[probe_channels["structure_acronym"].isin(target_structures)]
        if len(probe_channels) == 0:
            continue

        time_vals = lfp["time"].values
        lfp_channel_ids = set(lfp["channel"].values.tolist())

        for channel_id in probe_channels.index:
            if channel_id not in lfp_channel_ids:
                continue
            structure = probe_channels.loc[channel_id, "structure_acronym"]
            key = f"ch{channel_id}_{structure}"

            windows = np.full((len(omission_starts), n_bins), np.nan)
            channel_trace = lfp.sel(channel=channel_id).values
            for i, t0 in enumerate(omission_starts):
                lo = t0 + window[0]
                idx_lo = int(np.searchsorted(time_vals, lo))
                idx_hi = idx_lo + n_bins
                if idx_hi > len(time_vals) or idx_lo < 0:
                    continue
                windows[i] = channel_trace[idx_lo:idx_hi]
            saved_arrays[key] = windows

    if len(saved_arrays) == 0:
        print("  [提示] 没有提取到任何目标脑区的LFP channel")
        return

    npz_path = SESSION_CACHE_DIR / f"{ecephys_session_id}_lfp_omission.npz"
    np.savez_compressed(npz_path, **saved_arrays)
    print(f"  [cache_lfp_around_omissions] 已缓存 {len(saved_arrays)} 个channel的LFP -> {npz_path.name}")





# 官方文档确认：VBN每个session的stimulus_block编号含义是固定的
# (来源: allenswdb VBN-SessionData "Stimulus Presentations Table"章节)
VBN_BLOCK_INFO = {
    0: "active_change_detection",   # 主任务，active=True，mouse可以舔水获得奖励
    1: "gray_screen_brief",          # 短灰屏 —— 自发活动候选期
    2: "receptive_field_mapping",    # gabor感受野映射
    3: "gray_screen_long",           # 长灰屏 —— 自发活动候选期(通常是这个session里最长的一段)
    4: "full_field_flash",           # 全场闪光(80%对比度，黑/白)
    5: "passive_replay",             # 被动重放block0的刺激序列，active=False，舔水管收回
}


def identify_epochs(session):
    """
    识别session里的各个大epoch。
    """
    stim = session.stimulus_presentations
    end_col = _stim_end_col(stim)
    rows = []

    for block_id, block_df in stim.groupby("stimulus_block"):
        name = block_df["stimulus_name"].iloc[0] if "stimulus_name" in block_df.columns else "unknown"
        block_type = VBN_BLOCK_INFO.get(int(block_id), f"unknown_block_{block_id}")
        rows.append(dict(
            stimulus_block=block_id,
            block_type=block_type,
            stimulus_name=name,
            start_time=block_df["start_time"].min(),
            end_time=block_df[end_col].max(),
            duration=block_df[end_col].max() - block_df["start_time"].min(),
            n_presentations=len(block_df),
            is_spontaneous_like=block_type in ("gray_screen_brief", "gray_screen_long"),
        ))

    epochs = pd.DataFrame(rows)
    return epochs


# ============================================================
# PART D: 原始spike times缓存 (不分bin，不截窗——留给分析阶段自由处理)
# ============================================================

def cache_spike_times(session, unit_ids, h5_path):
    """把这些unit的原始spike times(秒)原样存到h5，每个unit一个dataset，
    之后随便怎么分bin/截窗都是从这里现算，不需要重新查AllenSDK。"""
    spike_times_dict = session.spike_times
    with h5py.File(h5_path, "w") as f:
        grp = f.create_group("spikes")
        n_saved = 0
        for uid in unit_ids:
            times = spike_times_dict.get(uid, np.array([]))
            grp.create_dataset(str(uid), data=np.asarray(times, dtype=np.float64),
                                compression="gzip")
            n_saved += 1
        f.attrs["n_units"] = n_saved
    print(f"  [cache_spike_times] 已缓存 {n_saved} 个神经元的原始spike times -> {h5_path.name}")


def cache_behavior_timeseries(session, h5_path):
    """连续行为学时间序列: running speed, pupil (若有), licks。"""
    with h5py.File(h5_path, "w") as f:
        try:
            running = session.running_speed
            f.create_dataset("running/timestamps", data=running["timestamps"].values, compression="gzip")
            f.create_dataset("running/speed", data=running["speed"].values, compression="gzip")
        except Exception as e:
            print(f"  [提示] running speed 缓存失败: {e}")

        try:
            eye = session.eye_tracking
            f.create_dataset("pupil/timestamps", data=eye["timestamps"].values, compression="gzip")
            # 不同版本字段名可能是 pupil_area / pupil_width 等，做个防御
            area_col = next((c for c in ["pupil_area", "pupil_width", "pupil_diameter"] if c in eye.columns), None)
            if area_col is not None:
                f.create_dataset("pupil/area", data=eye[area_col].values, compression="gzip")
        except Exception as e:
            print(f"  [提示] 无pupil/eye-tracking数据 ({e})，跳过")

        try:
            licks = session.licks
            f.create_dataset("licks/timestamps", data=licks["timestamps"].values, compression="gzip")
        except Exception as e:
            print(f"  [提示] 无lick数据 ({e})，跳过")

    print(f"  [cache_behavior_timeseries] -> {h5_path.name}")


# ============================================================
# PART E: 主执行流程
# ============================================================

def _process_one_session(cache, ecephys_session_id, session_meta_row, config):
    """处理单个session的完整提取流程(判断跳过/读nwb/建unit表/建trial表/
    建epoch/缓存spike和行为数据)，返回 (success, units_df)。

    spike times缓存(cache_spike_times)失败会让这个session被标记为"失败"，
    因为这是判断该session是否读取成功、需不需要自动换下一个候选的关键一步；
    其余步骤(trial表/epoch/行为学时间序列)失败只警告，不影响这个判断。
    """
    print(f"\n=== Session {ecephys_session_id} "
          f"(mouse {session_meta_row.get('mouse_id')}, "
          f"{session_meta_row.get('genotype')}, "
          f"{session_meta_row.get('experience_level')}) ===")

    spikes_path = SESSION_CACHE_DIR / f"{ecephys_session_id}_spikes.h5"
    if config.get("skip_already_extracted") and spikes_path.exists():
        print(f"  [跳过] {spikes_path.name} 已存在，视为已提取完成"
              f"（想强制重跑改 CONFIG['skip_already_extracted']=False）")
        units = build_unit_table_for_session(cache, ecephys_session_id, session_meta_row, config)
        if len(units) > 0:
            return True, units
        print(f"  [提示] 这个session按当前筛选条件没有合格神经元，不计入unit_master_table")
        return False, None

    try:
        session = cache.get_ecephys_session(ecephys_session_id=ecephys_session_id)
    except Exception as e:
        print(f"  [跳过] session加载失败: {e}")
        return False, None

    # ---- B: 神经元元数据 ----
    units = build_unit_table_for_session(cache, ecephys_session_id, session_meta_row, config)
    if len(units) == 0:
        print("  [跳过] 该session筛选后没有合格神经元")
        return False, None

    # ---- C: 增强trial表 + epoch信息 ----
    trials = None
    try:
        trials = build_enhanced_trial_table(session)
        trials.to_csv(SESSION_CACHE_DIR / f"{ecephys_session_id}_trials.csv")
    except Exception as e:
        print(f"  [警告] trial表构建失败: {e}")

    try:
        epochs = identify_epochs(session)
        epochs.to_csv(SESSION_CACHE_DIR / f"{ecephys_session_id}_epochs.csv", index=False)
    except Exception as e:
        print(f"  [警告] epoch识别失败: {e}")

    # ---- D: 原始spike times缓存 —— 这一步是"真正读到数据"的核心，失败就
    # 算这个session读取失败，触发自动换下一个候选(不再往下走行为学缓存/LFP) ----
    try:
        cache_spike_times(
            session, units.index.tolist(),
            SESSION_CACHE_DIR / f"{ecephys_session_id}_spikes.h5",
        )
    except Exception as e:
        print(f"  [跳过] spike times缓存失败，这个session不计入最终样本: {e}")
        return False, None

    # ---- 行为学时间序列缓存：失败不影响spike数据本身的可用性，只警告不算失败 ----
    try:
        cache_behavior_timeseries(
            session, SESSION_CACHE_DIR / f"{ecephys_session_id}_behavior.h5",
        )
    except Exception as e:
        print(f"  [警告] 行为学时间序列缓存失败(不影响spike数据可用性): {e}")

    # LFP提取(围绕omission事件)，默认关闭
    if config.get("extract_lfp") and trials is not None:
        try:
            cache_lfp_around_omissions(session, ecephys_session_id, trials, config)
        except Exception as e:
            print(f"  [警告] LFP提取失败: {e}")

    return True, units


def run_extraction_pipeline(config=CONFIG):
    cache = get_cache()
    candidate_sessions = select_sessions(cache, config)

    # 自动发现候选池里实际记录到的全部脑区，覆盖optional_structures
    # (在整个候选池上做，候选池是"可能会用到的session"的超集，不会漏)
    if config.get("extract_all_structures"):
        all_found = get_all_available_structures(cache, candidate_sessions.index.tolist())
        print(f"[extract_all_structures] 候选池里实际记录到的全部脑区: {all_found}")
        config["optional_structures"] = [s for s in all_found if s != config["required_structures"][0]]
        config["all_structures"] = config["required_structures"] + config["optional_structures"]

    all_unit_tables = []
    successful_session_ids = []
    is_manual = bool(config.get("manual_session_ids"))

    if is_manual:
        # 手动模式：精确处理给定的每一个session，没有"配额不够自动换下一个"
        # 这个概念(session_id是手动指定的，不存在"备选")
        for ecephys_session_id, session_meta_row in tqdm(
            candidate_sessions.iterrows(), total=len(candidate_sessions), desc="Processing sessions"
        ):
            success, units = _process_one_session(cache, ecephys_session_id, session_meta_row, config)
            if success:
                all_unit_tables.append(units)
                successful_session_ids.append(ecephys_session_id)

    else:
        # 自动模式下"读取失败就自动换下一个候选"的配额逻辑：
        # select_sessions()给的候选池已经按组(genotype, experience_level)排好、
        # 组内按unit_count从多到少排列。这里按组累计成功数，够了就跳过这组
        # 剩下的候选(省时间)，不够就一直往下试同组的下一个，直到候选用完。
        group_cols = ["genotype", "experience_level"]
        target = config["n_sessions_per_group"]
        group_success_count = {}

        for ecephys_session_id, session_meta_row in tqdm(
            candidate_sessions.iterrows(), total=len(candidate_sessions), desc="Processing sessions"
        ):
            group_key = tuple(session_meta_row[c] for c in group_cols)
            if group_success_count.get(group_key, 0) >= target:
                continue  # 这组已经凑够了，候选池里同组剩下的不用再试，省时间

            success, units = _process_one_session(cache, ecephys_session_id, session_meta_row, config)
            if success:
                all_unit_tables.append(units)
                successful_session_ids.append(ecephys_session_id)
                group_success_count[group_key] = group_success_count.get(group_key, 0) + 1
                print(f"  [配额进度] {group_key}: {group_success_count[group_key]}/{target}")
            else:
                print(f"  [自动换下一个候选补位] {group_key} 还差"
                      f" {target - group_success_count.get(group_key, 0)} 个，继续试下一个")

        print("\n[配额最终结果]")
        for group_key, cnt in group_success_count.items():
            if cnt >= target:
                print(f"  {group_key}: {cnt}/{target}  ✓ 凑够了")
            else:
                print(f"  {group_key}: {cnt}/{target}  未凑够 —— 候选池里这一组"
                      f"所有本地可用的session都试过了，还是差{target - cnt}个。"
                      f"要么去下载更多这组的session，要么接受{cnt}个。")
        missing_groups = set()
        if "genotypes" in config and config["genotypes"]:
            for g in config["genotypes"]:
                for lvl in config["experience_levels"]:
                    if (g, lvl) not in group_success_count:
                        missing_groups.add((g, lvl))
        for group_key in missing_groups:
            print(f"  {group_key}: 0/{target}  候选池里这一组一个能用的session都没有")

    # 最终manifest只包含真正提取成功、计入样本的session，不是候选池
    # (候选池只是"尝试过的名单"，包含失败的)
    if successful_session_ids:
        manifest = build_session_manifest(candidate_sessions.loc[successful_session_ids])
    else:
        manifest = build_session_manifest(candidate_sessions.iloc[0:0])
        print("\n[警告] 没有任何session成功提取")

    if all_unit_tables:
        unit_master_table = pd.concat(all_unit_tables)
        unit_master_table.to_csv(OUTPUT_DIR / "unit_master_table.csv")
        print(f"\n[完成] unit_master_table 共 {len(unit_master_table)} 个神经元，"
              f"来自 {len(successful_session_ids)} 个session，"
              f"已保存到 {OUTPUT_DIR / 'unit_master_table.csv'}")
    else:
        print("\n[警告] 没有任何session成功提取到神经元数据")

    return manifest


# ============================================================
# PART F: 通用分析工具函数
# ============================================================
#
# 这些函数直接吃 PART D 缓存下来的原始数据，"随取随切"，
# 不需要重新连S3。之后你想做论文里的哪个分析，从这里挑函数组合就行。

def get_actually_cached_session_ids(session_manifest):
    """session_manifest.csv 里列出的是"当初筛选条件选中"的session，不代表
    本地一定有完整缓存可用(比如提取到一半中断过，或者manifest是在换硬盘
    之前生成的)。这个函数实际检查 SESSION_CACHE_DIR 下每个session的
    _spikes.h5 和 _trials.csv 是否都存在，只返回真正可以拿来分析的session_id。
    """
    valid_ids = []
    for sid in session_manifest["ecephys_session_id"]:
        spikes_path = SESSION_CACHE_DIR / f"{sid}_spikes.h5"
        trials_path = SESSION_CACHE_DIR / f"{sid}_trials.csv"
        if spikes_path.exists() and trials_path.exists():
            valid_ids.append(sid)
    return valid_ids


def load_session_cache(ecephys_session_id):
    """一次性把某个session的所有本地缓存加载进内存，返回一个dict。"""
    session_id = str(ecephys_session_id)
    result = {}

    trials_path = SESSION_CACHE_DIR / f"{session_id}_trials.csv"
    if trials_path.exists():
        result["trials"] = pd.read_csv(trials_path, index_col=0)

    epochs_path = SESSION_CACHE_DIR / f"{session_id}_epochs.csv"
    if epochs_path.exists():
        result["epochs"] = pd.read_csv(epochs_path)

    spikes_path = SESSION_CACHE_DIR / f"{session_id}_spikes.h5"
    if spikes_path.exists():
        spike_times = {}
        with h5py.File(spikes_path, "r") as f:
            for uid in f["spikes"].keys():
                spike_times[int(uid)] = f["spikes"][uid][:]
        result["spike_times"] = spike_times

    behavior_path = SESSION_CACHE_DIR / f"{session_id}_behavior.h5"
    if behavior_path.exists():
        behavior = {}
        with h5py.File(behavior_path, "r") as f:
            if "running" in f:
                behavior["running_timestamps"] = f["running/timestamps"][:]
                behavior["running_speed"] = f["running/speed"][:]
            if "pupil" in f:
                behavior["pupil_timestamps"] = f["pupil/timestamps"][:]
                if "area" in f["pupil"]:
                    behavior["pupil_area"] = f["pupil/area"][:]
            if "licks" in f:
                behavior["lick_timestamps"] = f["licks/timestamps"][:]
        result["behavior"] = behavior

    return result


def bin_spikes_for_trials(spike_times, trial_start_times, window=(-0.05, 0.3), bin_width=0.001):
    """
    给定单个神经元的原始spike times，和一批trial的起始时间，
    返回 (n_trials, n_bins) 的0/1矩阵，窗口和bin宽度都可以随便传。
    这是替代你原来"预先切好50+250ms窗口存到h5"的做法——
    现在窗口是分析时才决定的参数，而不是提取时就写死的。
    """
    n_bins = int(round((window[1] - window[0]) / bin_width))
    n_trials = len(trial_start_times)
    out = np.zeros((n_trials, n_bins), dtype=np.uint8)

    spike_times = np.sort(spike_times)
    for i, t0 in enumerate(trial_start_times):
        lo, hi = t0 + window[0], t0 + window[1]
        sel = spike_times[(spike_times >= lo) & (spike_times < hi)]
        bin_idx = np.floor((sel - lo) / bin_width).astype(int)
        bin_idx = bin_idx[(bin_idx >= 0) & (bin_idx < n_bins)]
        out[i, bin_idx] = 1
    return out


def bin_spikes_population(spike_times_dict, unit_ids, trial_start_times,
                           window=(-0.05, 0.3), bin_width=0.001):
    """多个神经元版本，返回 (n_units, n_trials, n_bins)。"""
    n_bins = int(round((window[1] - window[0]) / bin_width))
    out = np.zeros((len(unit_ids), len(trial_start_times), n_bins), dtype=np.uint8)
    for i, uid in enumerate(unit_ids):
        out[i] = bin_spikes_for_trials(
            spike_times_dict.get(uid, np.array([])), trial_start_times, window, bin_width
        )
    return out


def exponential_smooth(traces, tau_ms=20, dt_ms=1):
    """causal指数平滑，和论文Methods里的滑动指数滤波一致。traces形状 (..., n_time)。"""
    alpha = 1 - np.exp(-dt_ms / tau_ms)
    out = np.zeros_like(traces, dtype=float)
    out[..., 0] = traces[..., 0]
    for t in range(1, traces.shape[-1]):
        out[..., t] = out[..., t - 1] + alpha * (traces[..., t] - out[..., t - 1])
    return out


def peak_latency_order(avg_traces):
    """avg_traces: (n_units, n_time)，按每个神经元峰值时间排序，返回排序索引。
    对应论文Fig.2的排序规则。"""
    peak_idx = np.argmax(avg_traces, axis=1)
    return np.argsort(peak_idx)


def rank_order_dissimilarity(trace_a, trace_b):
    """论文里的 D = 1 - Spearman rho，衡量两个条件下peak-latency order的差异程度。
    trace_a, trace_b: (n_units, n_time)，通常取同一批神经元在两个条件下的平均反应。"""
    peak_a = np.argmax(trace_a, axis=1)
    peak_b = np.argmax(trace_b, axis=1)
    rho, _ = spearmanr(peak_a, peak_b)
    return 1 - rho


def split_half_stability(spike_tensor, trial_mask, n_bootstrap=1, random_state=0):
    """
    论文Methods 4.5的split-half交叉验证：随机把trial分两半，
    分别算peak-latency order，再算两个order之间的Spearman相关。
    spike_tensor: (n_units, n_trials, n_time) 的0/1数组
    trial_mask: bool数组，先筛选出你关心的条件(比如都是change trial)
    """
    rng = np.random.default_rng(random_state)
    trial_idx = np.where(trial_mask)[0]
    rhos = []
    for _ in range(n_bootstrap):
        rng.shuffle(trial_idx)
        half = len(trial_idx) // 2
        idx_a, idx_b = trial_idx[:half], trial_idx[half:]
        trace_a = spike_tensor[:, idx_a, :].mean(axis=1)
        trace_b = spike_tensor[:, idx_b, :].mean(axis=1)
        peak_a = np.argmax(trace_a, axis=1)
        peak_b = np.argmax(trace_b, axis=1)
        rho, _ = spearmanr(peak_a, peak_b)
        rhos.append(rho)
    return np.mean(rhos), np.std(rhos)


def lifetime_sparseness(responses):
    """论文Eq.13。responses: (n_stimuli, n_neurons)，每行是该神经元对某个刺激的平均反应。
    返回每个神经元一个sparseness值 (n_neurons,)。"""
    n = responses.shape[0]
    num = 1 - (1.0 / n) * (responses.sum(axis=0) ** 2) / (responses ** 2).sum(axis=0)
    denom = 1 - 1.0 / n
    return num / denom


def population_sparseness(responses):
    """同样的公式，但是对每个刺激算跨神经元的sparseness。
    responses: (n_stimuli, n_neurons) -> 转置后对每行(每个刺激)算。"""
    return lifetime_sparseness(responses.T)


def get_spontaneous_windows(epochs_df, min_duration=CONFIG["min_spontaneous_duration"]):
    """从 identify_epochs() 的结果里挑出足够长的自发活动/灰屏 epoch。"""
    spont = epochs_df[epochs_df["is_spontaneous_like"] & (epochs_df["duration"] >= min_duration)]
    return spont[["start_time", "end_time", "duration", "stimulus_name"]].reset_index(drop=True)


def firing_rate_in_window(spike_times, start, end):
    n = np.sum((spike_times >= start) & (spike_times < end))
    return n / (end - start) if end > start else np.nan


def population_firing_rates_in_window(spike_times_dict, unit_ids, start, end):
    return np.array([firing_rate_in_window(spike_times_dict.get(uid, np.array([])), start, end)
                      for uid in unit_ids])


def fano_factor(spike_times, trial_windows):
    """trial_windows: list of (start, end) 元组，同一条件下的多个重复窗口。"""
    counts = np.array([
        np.sum((spike_times >= s) & (spike_times < e)) for s, e in trial_windows
    ])
    if counts.mean() == 0:
        return np.nan
    return counts.var() / counts.mean()


# ============================================================
# 使用示例
# ============================================================
#
# 【算力有限，先调2、3个session试试】在跑之前把CONFIG改成手动模式：
# ```python
# CONFIG["manual_session_ids"] = [1052533639, 1052374549]   # 换成你自己要的session_id
# manifest = run_extraction_pipeline(CONFIG)
# ```
# 想加到3个、5个，往这个list里继续加session_id就行，其余代码完全不用改。
#
# 【以后换到算力更强的机器，批量/全量跑】把manual_session_ids设回None，
# 用n_sessions_per_group控制规模（或者直接设成一个很大的数做全量提取）：
# ```python
# CONFIG["manual_session_ids"] = None
# CONFIG["n_sessions_per_group"] = 6   # 以后可以调大，比如20或不设上限
# manifest = run_extraction_pipeline(CONFIG)
# ```
#
# 运行提取（第一次跑，会连S3下载，比较慢）:
# ```python
# manifest = run_extraction_pipeline()
# ```
#
# 之后任何时候做分析，只需要：
# ```python
# unit_master = pd.read_csv(OUTPUT_DIR / "unit_master_table.csv", index_col=0)
# session_id = unit_master["ecephys_session_id"].unique()[0]
# cache_data = load_session_cache(session_id)
#
# trials = cache_data["trials"]
# spike_times = cache_data["spike_times"]
# v1_units = unit_master[(unit_master.ecephys_session_id == session_id) &
#                        (unit_master.structure_acronym == "VISp")].index.tolist()
#
# # 例：复现论文Fig.2A —— change vs no-change的peak-latency排序
# change_trials = trials[trials["is_change"] == True]["start_time"].values
# nochange_trials = trials[trials["is_change"] == False]["start_time"].values
#
# spikes_change = bin_spikes_population(spike_times, v1_units, change_trials,
#                                        window=(-0.05, 0.3), bin_width=0.001)
# spikes_nochange = bin_spikes_population(spike_times, v1_units, nochange_trials,
#                                          window=(-0.05, 0.3), bin_width=0.001)
#
# trace_change = exponential_smooth(spikes_change.mean(axis=1))
# trace_nochange = exponential_smooth(spikes_nochange.mean(axis=1))
#
# D = rank_order_dissimilarity(trace_change, trace_nochange)
# print("Rank-order dissimilarity (change vs no-change):", D)
#
# order = peak_latency_order(trace_change)
# import matplotlib.pyplot as plt
# plt.imshow(trace_change[order], aspect="auto", cmap="Blues")
# ```
#
# 例：spontaneous期的population firing rate + lifetime sparseness
# ```python
# epochs = cache_data["epochs"]
# spont_windows = get_spontaneous_windows(epochs)
# start, end = spont_windows.iloc[0][["start_time", "end_time"]]
# rates = population_firing_rates_in_window(spike_times, v1_units, start, end)
# print("Spontaneous population mean firing rate (Hz):", np.nanmean(rates))
# ```

if __name__ == "__main__":
    require_cache_dirs()
    run_extraction_pipeline()
