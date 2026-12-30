"""
spacetime_decoding.py —— 故事线 A 第一刀：图像身份/变化信息的脑区×时间解码地图
====================================================================================

科学问题（毕设标题的直接展开）：
    同一个 session 内（多探针同步记录），"图像身份信息"和"变化信息"分别在
    丘脑（LGd）、初级视皮层（VISp）、海马（CA1）的刺激后第几毫秒变得
    可从群体活动中解码？

    产出形式 = 每个脑区一条"可解码性-时间"曲线 → 最终汇总为
    脑区 × 时间的两张地图（身份一张、变化一张）。

设计要点（写笔记时以此为纲）：
    1. 窗口：20ms 窗 / 10ms 步长，覆盖刺激后 0-250ms（24 个窗口）。
    2. 解码器：LDA + 5-fold 交叉验证；身份信息=8 分类（chance=1/8），
       变化信息=二分类（change vs 同图连续 repeat，balanced accuracy，
       chance=0.5）。变化解码只在【同一图片内部的 repeat】与【change】
       之间做，防止解码器靠图片身份蒙混。
    3. null：标签打乱 20 次，取每窗口准确率的 95% 分位作为显著阈值。
    4. 公平性：脑区间神经元数差数倍 → matched-N（每区抽 20 个神经元，
       重复 10 次平均；不足 20 个则全用并标注）。跨脑区只比较曲线的
       时间形态（起跳/达峰），不直接比准确率绝对值。
    5. trial 筛选口径与 late_window_contributors.py / TEST 1 一致：
       真实图片、排除 omission、排除舔水潜伏期 <100ms 的 trial。
    6. 统计纪律：session 为单位；单 session 曲线只是原型，正式结论
       在队列版做（后续仿照 late_window 扩展 run_cohort）。

复用说明：
    - vbn_extraction.load_session_cache / OUTPUT_DIR（与此前所有分析同源）
    - trials 筛选、searchsorted 计数套路沿用 late_window_contributors.py
    - matched-N 思路沿用 template_matching.py 的对照设计

用法：
    python spacetime_decoding.py   # 单 session 原型（1044385384：VISp/LGd/CA1）
    队列版写好入口后一律 sbatch。

输出（OUTPUT_DIR/spacetime_figures/）：
    {session_id}_spacetime_curves.csv   每行=脑区×窗口的准确率与null阈值
    {session_id}_spacetime.png          双面板：身份信息曲线 / 变化信息曲线
"""

import numpy as np
import pandas as pd
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, accuracy_score

from vbn_extraction import OUTPUT_DIR, load_session_cache

# ============================================================
# 参数
# ============================================================

SESSION_ID = 1044385384     # 原型锚点（5 探针 21 脑区，VISp/LGd/CA1 都有）

PROTO_REGIONS = ["VISp", "LGd", "CA1"]   # 原型三脑区（丘脑/皮层/海马各一）

# 全地图脑区清单：丘脑(LGd/LP) + 视皮层6区 + 海马三亚区
ALL_REGIONS = ["LGd", "LP",
               "VISp", "VISl", "VISal", "VISam", "VISpm", "VISrl",
               "CA1", "CA3", "DG"]

WINDOW = 0.020              # 20ms 解码窗
WINDOW_STEP = 0.010         # 10ms 步长
T_MAX = 0.250               # 覆盖到刺激后 250ms

N_MATCH = int(os.environ.get("SPACETIME_NMATCH", 20))  # matched-N：每脑区抽样神经元数（默认20）
N_MATCH_REPEATS = int(os.environ.get("SPACETIME_REPEATS", 10))   # 重复抽样次数

N_NULL_SHUFFLES = int(os.environ.get("SPACETIME_NULLS", 20))  # 标签打乱次数 → 95% 分位阈值
N_SPLITS = 5                # 交叉验证折数

# 解码器选择（佐证用）：默认 LDA；SPACETIME_DECODER=logreg 换逻辑回归（Qi 的口径）
DECODER = os.environ.get("SPACETIME_DECODER", "lda")

MIN_UNITS = 10              # 脑区神经元少于此数则跳过
MIN_TRIALS_PER_CLASS = 20   # 变化解码每个类别的最少 trial 数

REGION_COLORS = {
    "VISp": "#bcbd22", "LGd": "#d62728", "LP": "#9467bd",
    "CA1": "#1f77b4", "CA3": "#ff7f0e", "DG": "#2ca02c",
}

LICK_LATENCY_MIN = 0.100    # 与既有分析同口径的舔水污染排除

FIG_DIR = OUTPUT_DIR / os.environ.get("SPACETIME_OUTDIR", "spacetime_figures")

# 时间窗模式：sliding（默认，20ms 滑窗/10ms 步长）或 cumulative
# （累计窗：0-10, 0-20, …, 0-250ms，Bennett 口径）
WINDOW_MODE = os.environ.get("SPACETIME_WINDOW_MODE", "sliding")
# 基线扣除模式：
#   subtract_trial：逐试次扣刺激前 50ms 基线率（Bennett 口径）
#   subtract_mean：扣跨试次平均基线率（检验逐试次估计噪声注入机制）
#   none：不扣基线
# 默认值随窗口模式：cumulative 默认 subtract_trial（Bennett 口径，现行行为），
# sliding 默认 none（保持历史滑窗行为不变）；显式设置环境变量可覆盖，
# 如 sliding + subtract_trial 用于 2×2 析因对照的最后一格。
_bm = os.environ.get("SPACETIME_BASELINE_MODE")
BASELINE_MODE = _bm if _bm else ("subtract_trial" if WINDOW_MODE == "cumulative" else "none")
BASELINE_WIN = 0.050          # 刺激前基线窗（s）：该窗内的平均活动作为基线
RANDOM_STATE = 42
BALANCE_CHANGE = os.environ.get("SPACETIME_BALANCE_CHANGE", "0") == "1"
TARGETS = os.environ.get("SPACETIME_TARGETS", "identity,change").split(",")


# ============================================================
# Step 1: trials 筛选（与 late_window_contributors.py 同口径）
# ============================================================

def load_filtered_trials(cache):
    trials = cache["trials"]
    trials = trials[trials["image_name"].notna()
                    & (trials["image_name"] != "omitted")
                    & (~trials.get("omitted", False).astype(bool))].copy()
    if "active" in trials.columns and trials["active"].notna().any():
        trials = trials[trials["active"].fillna(True)]
    if "trial_response_time" in trials.columns:
        latency = trials["trial_response_time"] - trials["start_time"]
        trials = trials[~(latency < LICK_LATENCY_MIN).fillna(False)]
    return trials


# 合并脑区组（pool50 实验用）：丘脑总体 / 海马总体
REGION_GROUPS = {"THAL": ["LGd", "LP"],
                 "HPC": ["CA1", "CA3", "DG"]}


def get_region_units(session_id, structure, spike_times):
    um = pd.read_csv(OUTPUT_DIR / "unit_master_table.csv", index_col="unit_id")
    structures = REGION_GROUPS.get(structure, [structure])
    sess = um[(um["ecephys_session_id"] == session_id)
              & (um["structure_acronym"].isin(structures))]
    return [u for u in sess.index.tolist() if u in spike_times]


# ============================================================
# Step 2: 时间分辨计数张量（n_windows × n_trials × n_units）
# ============================================================

def window_centers():
    starts = np.arange(0, T_MAX - WINDOW + 1e-9, WINDOW_STEP)
    return starts, starts + WINDOW / 2


def window_ends():
    """累计窗模式的时间点：10ms 分箱，0-10, 0-20, …, 0-250ms。
    返回各累计窗的右端点（s）。"""
    return np.arange(WINDOW_STEP, T_MAX + 1e-9, WINDOW_STEP)


def build_count_tensor(spike_times, unit_ids, event_times):
    """对每个窗口统计 spike 数，再按 BASELINE_MODE 扣除刺激前 50ms 窗的
    基线活动（扣除量 = 窗长 × 基线率，subtract_trial 逐试次 /
    subtract_mean 用跨试次均值 / none 不扣）：
      sliding：窗口 [t0+start, t0+start+WINDOW)，默认不扣（历史行为）；
      cumulative：窗口 [t0, t0+end)，end = 10…250ms，默认逐试次扣。
    基线口径说明：Bennett 原文未明确基线是逐试次还是试次平均、
    是否逐窗重估；subtract_trial 与 PSTH/调制指数方法的"刺激前
    50ms 平均活动"一致；subtract_mean / none 为排查"基线扣除
    是否压制丘脑弱信号"的对照组（见 notes/丘脑change衰减排查）。
    返回 (n_windows, n_trials, n_units)。searchsorted 一次性向量化。"""
    n_t = len(event_times)
    if WINDOW_MODE == "cumulative":
        ends = window_ends()
        n_w = len(ends)
    else:
        starts, _ = window_centers()
        n_w = len(starts)
    X = np.zeros((n_w, n_t, len(unit_ids)))
    for j, uid in enumerate(unit_ids):
        st = spike_times[uid]
        t0 = event_times[None, :]                       # (1, n_t)
        lo = np.searchsorted(st, np.repeat(t0, n_w, axis=0).ravel()).reshape(n_w, n_t)
        if WINDOW_MODE == "cumulative":
            hi = np.searchsorted(st, (t0 + ends[:, None]).ravel()).reshape(n_w, n_t)
            X[:, :, j] = hi - lo
            if BASELINE_MODE != "none":
                bl = np.searchsorted(st, (t0 - BASELINE_WIN).ravel()).reshape(1, n_t)
                base_rate = (lo[0] - bl[0]) / BASELINE_WIN  # 每试次基线率
                if BASELINE_MODE == "subtract_mean":
                    base_rate = np.full_like(base_rate, base_rate.mean())
                X[:, :, j] -= ends[:, None] * base_rate[None, :]
        else:
            t0w = event_times[None, :] + starts[:, None]  # (n_w, n_t)
            lo = np.searchsorted(st, t0w.ravel()).reshape(n_w, n_t)
            hi = np.searchsorted(st, (t0w + WINDOW).ravel()).reshape(n_w, n_t)
            X[:, :, j] = hi - lo
            if BASELINE_MODE != "none":
                bl = np.searchsorted(st, (t0 - BASELINE_WIN).ravel()).reshape(1, n_t)
                base_rate = (lo[0] - bl[0]) / BASELINE_WIN  # 每试次基线率
                if BASELINE_MODE == "subtract_mean":
                    base_rate = np.full_like(base_rate, base_rate.mean())
                X[:, :, j] -= WINDOW * base_rate[None, :]
    return X


# ============================================================
# Step 3: 单窗口解码 + 标签打乱 null
# ============================================================

def _make_clf():
    if DECODER == "logreg":
        return LogisticRegression(max_iter=500)
    return LinearDiscriminantAnalysis()


def _decode_acc(X, y, scorer, rng, n_shuffles=N_NULL_SHUFFLES):
    """X: (n_windows, n_trials, n_units)。返回 (acc_real, null95) 两条曲线。"""
    cv = StratifiedKFold(N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    acc_real = np.zeros(X.shape[0])
    for w in range(X.shape[0]):
        scores = []
        for tr, te in cv.split(X[w], y):
            clf = _make_clf()
            clf.fit(X[w][tr], y[tr])
            scores.append(scorer(y[te], clf.predict(X[w][te])))
        acc_real[w] = np.mean(scores)

    null_acc = np.zeros((n_shuffles, X.shape[0]))
    for b in range(n_shuffles):
        y_sh = rng.permutation(y)
        for w in range(X.shape[0]):
            scores = []
            for tr, te in cv.split(X[w], y_sh):
                clf = _make_clf()
                clf.fit(X[w][tr], y_sh[tr])
                scores.append(scorer(y_sh[te], clf.predict(X[w][te])))
            null_acc[b, w] = np.mean(scores)
    return acc_real, np.percentile(null_acc, 95, axis=0)


def decode_with_matched_n(X, y, scorer, rng):
    """matched-N：抽 20 个神经元重复解码取平均（不足则全用）。
    返回 (acc, null95, n_used, n_repeats)。"""
    n_units = X.shape[2]
    if n_units <= N_MATCH:
        acc, null95 = _decode_acc(X, y, scorer, rng)
        return acc, null95, n_units, 1
    accs, nulls = [], []
    for rep in range(N_MATCH_REPEATS):
        idx = rng.choice(n_units, N_MATCH, replace=False)
        acc, null95 = _decode_acc(X[:, :, idx], y, scorer, rng)
        accs.append(acc)
        nulls.append(null95)
    return np.mean(accs, axis=0), np.mean(nulls, axis=0), N_MATCH, N_MATCH_REPEATS


# ============================================================
# Step 4: 单 session 原型主流程
# ============================================================

def run_single_session(session_id=SESSION_ID, regions=PROTO_REGIONS, save_fig=True):
    cache = load_session_cache(session_id)
    spike_times = cache["spike_times"]
    trials = load_filtered_trials(cache)
    event_times = trials["start_time"].values
    if WINDOW_MODE == "cumulative":
        centers = window_ends()      # 时间轴取累计窗右端点
    else:
        _, centers = window_centers()
    rng = np.random.default_rng(RANDOM_STATE)

    # 两类解码标签
    y_identity = trials["image_name"].values
    is_change = trials["is_change"].astype(bool).values
    is_repeat = (trials["image_name"].values
                 == trials["previous_image_name"].values)
    ch_mask = is_change | is_repeat
    if BALANCE_CHANGE:
        change_idx = np.where(is_change)[0]
        repeat_idx = np.where(is_repeat)[0]
        n_per_class = min(len(change_idx), len(repeat_idx))
        if n_per_class:
            ch_mask = np.zeros(len(trials), dtype=bool)
            ch_mask[change_idx] = True
            ch_mask[rng.choice(repeat_idx, n_per_class, replace=False)] = True
    y_change = is_change[ch_mask].astype(int)
    if min(np.bincount(y_change)) < MIN_TRIALS_PER_CLASS:
        print(f"[{session_id}] change/repeat trial 数不足，跳过变化解码")
        y_change = None

    rows = []
    for region in regions:
        unit_ids = get_region_units(session_id, region, spike_times)
        if len(unit_ids) < MIN_UNITS:
            print(f"[{session_id}] {region} 神经元不足({len(unit_ids)})，跳过")
            continue
        X = build_count_tensor(spike_times, unit_ids, event_times)

        if "identity" in TARGETS:
            acc, null95, n_used, n_rep = decode_with_matched_n(
                X, y_identity, accuracy_score, rng)
            for w in range(len(centers)):
                rows.append(dict(session_id=session_id, region=region,
                                 target="identity", t_ms=centers[w]*1000,
                                 acc=acc[w], null95=null95[w],
                                 n_units=n_used, n_repeats=n_rep))
            print(f"[{session_id}] {region} identity: "
                  f"峰值 {acc.max():.3f} @ {centers[acc.argmax()]*1000:.0f}ms "
                  f"(chance=0.125)")

        if y_change is not None and "change" in TARGETS:
            acc, null95, n_used, n_rep = decode_with_matched_n(
                X[:, ch_mask, :], y_change, balanced_accuracy_score, rng)
            for w in range(len(centers)):
                rows.append(dict(session_id=session_id, region=region,
                                 target="change", t_ms=centers[w]*1000,
                                 acc=acc[w], null95=null95[w],
                                 n_units=n_used, n_repeats=n_rep))
            print(f"[{session_id}] {region} change:   "
                  f"峰值 {acc.max():.3f} @ {centers[acc.argmax()]*1000:.0f}ms "
                  f"(chance=0.5)")

    df = pd.DataFrame(rows)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = FIG_DIR / f"{session_id}_spacetime_curves.csv"
    df.to_csv(csv_path, index=False)
    print(f"已保存: {csv_path}")
    if save_fig:
        plot_session(df, session_id)
    return df


def plot_session(df, session_id):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    for ax, target, chance in [(axes[0], "identity", 0.125),
                               (axes[1], "change", 0.5)]:
        sub_all = df[df["target"] == target]
        for region, sub in sub_all.groupby("region"):
            sub = sub.sort_values("t_ms")
            ax.plot(sub["t_ms"], sub["acc"], "-", lw=2, label=region)
            ax.plot(sub["t_ms"], sub["null95"], ":", lw=1,
                    color=ax.lines[-1].get_color())
            sig = sub["acc"] > sub["null95"]
            ax.scatter(sub["t_ms"][sig], sub["acc"][sig], s=12,
                       color=ax.lines[-1].get_color(), zorder=3)
        ax.axhline(chance, color="gray", ls="--", lw=1)
        ax.set_xlabel("time after stimulus onset (ms)")
        ax.set_ylabel("decoding accuracy")
        ax.set_title(f"{target} decoding (dots = above null95)")
        ax.legend()
    fig.suptitle(f"session {session_id} — spacetime decoding prototype")
    fig.tight_layout()
    out = FIG_DIR / f"{session_id}_spacetime.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"已保存: {out}")


# ============================================================
# Step 5: n=14 队列版
# ============================================================

COHORT_14 = {
    "Familiar": [1119946360, 1099598937, 1065449881, 1055221968,
                 1067588044, 1062755779, 1081090969],
    "Novel":    [1120251466, 1104297538, 1081431006, 1044594870,
                 1065908084, 1117148442, 1109889304],
}


def _run_tag():
    from datetime import datetime
    return datetime.now().strftime("%Y%m%d_%H%M")


def onset_latency(sub, min_consecutive=2):
    """起跳潜伏期：首次连续 min_consecutive 个窗口显著（acc > null95）的
    窗口中心时间（ms）。全不显著返回 NaN。"""
    sub = sub.sort_values("t_ms")
    sig = (sub["acc"] > sub["null95"]).values
    t = sub["t_ms"].values
    for i in range(len(sig) - min_consecutive + 1):
        if sig[i:i + min_consecutive].all():
            return t[i]
    return np.nan


def halfmax_latency(sub, target):
    """half-max 潜伏期（Bennett 口径）：latency = 上升段半峰值首次
    达标的时间（ms）。threshold = floor + 0.5×(peak − floor)，
    floor 取 chance（identity 0.125 / change 0.5）——地板之上才有
    "上升"，原始 acc 直接取半峰值会因阈值沉到地板以下而退化。
    累计窗信息量单调递增，按单窗判定，不要求连续窗。
    不做质控，保留所有 session；峰值不超过 floor 时记 NaN。"""
    floor = 0.125 if target == "identity" else 0.5
    sub = sub.sort_values("t_ms")
    acc = sub["acc"].values
    t = sub["t_ms"].values
    peak = np.nanmax(acc) if len(acc) else np.nan
    if not np.isfinite(peak) or peak <= floor:
        return np.nan
    thr = floor + 0.5 * (peak - floor)
    hit = np.where(acc >= thr)[0]
    return t[hit[0]] if len(hit) else np.nan


def run_cohort(session_ids=None, regions=PROTO_REGIONS):
    """逐 session 跑原型管线（不再逐 session 出图，避免小文件刷屏），
    汇总曲线长表 + 起跳潜伏期表 + 队列图。"""
    if session_ids is None:
        session_ids = COHORT_14["Familiar"] + COHORT_14["Novel"]

    dfs = []
    for sid in session_ids:
        # 断点续跑（脑区级）：已有的 per-session csv 里缺的脑区才补算，
        # 算完与旧结果合并写回，已齐的 session 直接读取跳过。
        existing = FIG_DIR / f"{sid}_spacetime_curves.csv"
        if existing.exists():
            df_old = pd.read_csv(existing)
            missing = [r for r in regions
                       if r not in df_old["region"].unique()]
            if not missing:
                print(f"[{sid}] 已有全部脑区产物，读取并跳过", flush=True)
                dfs.append(df_old)
                continue
            print(f"[{sid}] 补算缺失脑区: {missing}", flush=True)
            df_new = run_single_session(sid, regions=missing, save_fig=False)
            df = pd.concat([df_old, df_new], ignore_index=True)
            df.to_csv(existing, index=False)
            dfs.append(df)
            continue
        try:
            df = run_single_session(sid, regions=regions, save_fig=False)
            dfs.append(df)
        except Exception as e:
            print(f"[{sid}] 失败（跳过，不影响其余 session）: {e}", flush=True)
    df_all = pd.concat(dfs, ignore_index=True)

    lat_rows = []
    if WINDOW_MODE == "cumulative":
        def lat_fn(sub, target):
            return halfmax_latency(sub, target)
        lat_method = "halfmax"
    else:
        def lat_fn(sub, target):
            return onset_latency(sub)
        lat_method = "onset2"
    for (sid, region, target), sub in df_all.groupby(["session_id", "region", "target"]):
        lat_rows.append(dict(session_id=sid, region=region, target=target,
                             onset_ms=lat_fn(sub, target),
                             latency_method=lat_method,
                             peak_acc=sub["acc"].max(),
                             peak_ms=sub.loc[sub["acc"].idxmax(), "t_ms"]))
    lat = pd.DataFrame(lat_rows)

    tag = _run_tag()
    csv_curves = FIG_DIR / f"cohort_curves_{tag}.csv"
    csv_lat = FIG_DIR / f"cohort_onsets_{tag}.csv"
    df_all.to_csv(csv_curves, index=False)
    lat.to_csv(csv_lat, index=False)
    print(f"\n已保存: {csv_curves}\n已保存: {csv_lat}")

    _print_cohort_stats(lat)
    plot_cohort(lat, df_all, tag)
    return df_all, lat


def _print_cohort_stats(lat):
    print("\n" + "=" * 60)
    print("队列统计：起跳潜伏期（ms，session 为统计单位）")
    print("=" * 60)
    for target in ["identity", "change"]:
        print(f"\n--- {target} ---")
        for region, sub in lat[lat["target"] == target].groupby("region"):
            v = sub["onset_ms"].dropna()
            print(f"  {region:6s}: 起跳 {v.median():.0f}ms "
                  f"(中位, {len(v)}/{len(sub)} 有显著段), "
                  f"峰值准确率中位 {sub['peak_acc'].median():.3f}")


def plot_cohort(lat, df_all, tag):
    """四联图：(上) 各脑区 session 中位曲线；(下) 潜伏期分布。"""
    # t_ms 存在浮点尘埃（如 99.99999999999999 与 100.0 变体），
    # groupby 前必须 round，否则同一时刻被拆成两组、曲线出现畸变
    df_all = df_all.copy()
    df_all["t_ms"] = df_all["t_ms"].round(3)
    # latency 指标随模式不同（halfmax / onset2），标注跟随 latency_method，
    # 避免图上文案与实际指标不符
    method = (lat["latency_method"].iloc[0]
              if "latency_method" in lat.columns and len(lat) else "onset")
    lat_label = {"halfmax": "half-max latency (ms)",
                 "onset2": "onset latency (ms)"}.get(method, f"{method} latency (ms)")
    # 总标题标明实验配置，使图脱离文件名也能识别
    n_sess = df_all["session_id"].nunique()
    if WINDOW_MODE == "cumulative":
        bl = {"subtract_trial": "baseline-subtracted (per-trial)",
              "subtract_mean": "baseline-subtracted (trial-mean)",
              "none": "no baseline subtraction"}.get(BASELINE_MODE, BASELINE_MODE)
        win_desc = f"cumulative windows, {bl}"
    else:
        win_desc = "sliding windows (20ms/10ms step)"
        if BASELINE_MODE != "none":
            bl = {"subtract_trial": "baseline-subtracted (per-trial)",
                  "subtract_mean": "baseline-subtracted (trial-mean)"
                  }.get(BASELINE_MODE, BASELINE_MODE)
            win_desc += f", {bl}"
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(f"n={n_sess} {win_desc}, latency={method}", fontsize=13)
    for j, (target, chance) in enumerate([("identity", 0.125), ("change", 0.5)]):
        ax = axes[0, j]
        sub_all = df_all[df_all["target"] == target]
        if not len(sub_all):
            ax.axis("off")
            axes[1, j].axis("off")
            continue
        for region, sub in sub_all.groupby("region"):
            med = sub.groupby("t_ms")["acc"].median()
            ax.plot(med.index, med.values, lw=2, label=region)
        ax.axhline(chance, color="gray", ls="--", lw=1)
        ax.set_xlim(0, T_MAX * 1000)
        ax.set_xlabel("time (ms)"); ax.set_ylabel("median accuracy")
        ax.set_title(f"{target}: cross-session median curves")
        ax.legend()

        ax = axes[1, j]
        sub = lat[lat["target"] == target]
        regions = sorted(sub["region"].unique())
        data = [sub[sub["region"] == r]["onset_ms"].dropna().values for r in regions]
        ax.boxplot(data, tick_labels=regions, showfliers=True)
        ax.set_ylabel(lat_label)
        ax.set_title(f"{target}: {method} latency by region")

    fig.tight_layout()
    out = FIG_DIR / f"cohort_summary_{tag}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"已保存: {out}")


def hit_rt_median(session_ids):
    """跨 session 的 hit 试次反应时中位数（ms）。当前未使用
    （plot_cohort 不再叠加 RT 线），保留以备后续行为分析复用。
    hit = change 试次且 trial_response_time 有记录。"""
    rts = []
    for sid in session_ids:
        try:
            cache = load_session_cache(sid)
            trials = load_filtered_trials(cache)
            hit = trials[trials["is_change"].astype(bool)
                         & trials["trial_response_time"].notna()]
            rt = (hit["trial_response_time"] - hit["start_time"]) * 1000
            rts.append(rt.median())
        except Exception:
            continue
    rts = pd.Series(rts).dropna()
    return float(rts.median()) if len(rts) else None


# ============================================================
# 入口（环境变量控制，便于 sbatch 脚本复用）
# ============================================================
# SPACETIME_MODE:     "single"（单 session 原型）或 "cohort"（队列，默认）
# SPACETIME_REGIONS:  逗号分隔脑区列表，默认 ALL_REGIONS
# SPACETIME_SESSIONS: 逗号分隔 session 列表，默认 COHORT_14 全部

if __name__ == "__main__":
    import os
    mode = os.environ.get("SPACETIME_MODE", "cohort")
    regions = (os.environ.get("SPACETIME_REGIONS").split(",")
               if os.environ.get("SPACETIME_REGIONS") else ALL_REGIONS)
    if mode == "single":
        run_single_session(regions=regions)
    else:
        sessions = ([int(s) for s in os.environ["SPACETIME_SESSIONS"].split(",")]
                    if os.environ.get("SPACETIME_SESSIONS") else None)
        run_cohort(session_ids=sessions, regions=regions)
