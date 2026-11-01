"""
late_window_contributors.py —— 故事线 B 第一步：谁在贡献 V1 晚期"第二波"？
====================================================================================

背景（故事线 B，详见 notes/毕设三条故事线构想.md）：
    发现 5 是目前最稳健的结果：VISp 在 60-100ms（晚期窗）携带 20-60ms
    （早期窗）线性外推解释不了的额外图像身份信息。本脚本回答它的下
    一个问题：这批额外信息是【哪些神经元】贡献的？

    - 如果高贡献神经元集中在深层 → 支持反馈接收端假说
    - 如果 FS（窄波形，多为抑制性中间神经元）占比高 → 指向局部环路重组
    - 如果高贡献神经元 = 早期那批的延续 → "同一批神经元持续精细化"
      如果是另一批 → "晚期新募集了一群神经元"

方法（方案 B，轻量版）：
    逐神经元的单变量判别力——对每个 VISp 神经元，分别在早期窗和晚期
    窗内统计每个 trial 的 spike 计数，对 8 张图片做单因素 ANOVA，
    F 统计量即"该神经元在此窗口的图像判别力"。配合图片标签打乱的
    permutation null（B 次），得到每个神经元"超出机会水平"的选择性
    （delta_F = F_real − mean(F_null)），并用 BH-FDR 控制多重比较。

    与 TEST 1 的口径保持一致：
      EARLY_WINDOW = 20-60ms, LATE_WINDOW = 60-100ms（刺激出现后起算）
      排除 omission 拍与非图片 trial；排除舔水潜伏期 < 100ms 的 trial
      （避免晚期窗混入舔水/奖赏相关活动）。

已知限制（如实声明）：
    1. VBN 官方 units 表没有 cortical_layer 字段，深度分析只能使用
       dorsal_ventral_ccf_coordinate 作为粗略的深度代理，不能严格
       对应 L4/L5/L6。
    2. 单变量 F 只衡量神经元"各自"的判别力，不包含协同编码的贡献
       （那是置换检验方案 A 的活，视本步结果再决定是否上马）。
    3. 统计纪律与 template_matching 相同：正式统计以 session 为单位，
       跨 session 合并神经元做分布分析时需注明是描述性的。

用法：
    python late_window_contributors.py        # 单 session 原型（锚点 1044385384）
    全队列/试点版走 sbatch（见 run_late_window.sbatch）。

输出（OUTPUT_DIR/late_window_figures/ 下）：
    {session_id}_late_contrib.csv    每神经元一行：F_early/F_late/null/p 等
    {session_id}_late_contrib.png    三联图：早晚期散点、深度关系、RS/FS 对比
    cohort_summary_{tag}.csv         队列版：所有 session 神经元合并表
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as _stats

from vbn_extraction import OUTPUT_DIR, load_session_cache

# ============================================================
# 参数
# ============================================================

SESSION_ID = 1044385384     # 单 session 原型锚点（wt/wt Familiar，VISp 神经元约 100）

EARLY_WINDOW = (0.020, 0.060)   # 与 analysis.py TEST 1 完全一致
LATE_WINDOW = (0.060, 0.100)

STRUCTURE = "VISp"
MIN_UNITS = 10                # 少于此不分析
MIN_TRIALS_PER_IMAGE = 10     # 每张图至少这么多 trial 才做 ANOVA

N_NULL_SHUFFLES = 100         # 图片标签打乱次数；per-unit p 分辨率 1/(B+1)≈0.01
FDR_Q = 0.05                  # BH-FDR 阈值

LICK_LATENCY_MIN = 0.100      # 舔水潜伏期满于此值的 trial 排除（晚期窗防污染）

FIG_DIR = OUTPUT_DIR / "late_window_figures"

RANDOM_STATE = 42


# ============================================================
# Step 1: 特征构建（trial × unit 的 spike 计数矩阵，早/晚各一）
# ============================================================

def build_count_matrices(session_id):
    """返回 dict：early/late 计数矩阵、图片标签、unit_ids、神经元元信息表。

    trial 筛选与 TEST 1 同口径：真实图片、排除 omission、排除舔水过早的
    trial。元信息来自 unit_master_table（含波形分类与深度坐标）。
    """
    cache = load_session_cache(session_id)
    spike_times, trials = cache["spike_times"], cache["trials"]

    trials = trials[trials["image_name"].notna()
                    & (trials["image_name"] != "omitted")
                    & (~trials.get("omitted", False).astype(bool))].copy()
    if "active" in trials.columns and trials["active"].notna().any():
        trials = trials[trials["active"].fillna(True)]

    # 舔水污染排除：trial_response_time 是绝对时间，减去 start_time 得潜伏期
    if "trial_response_time" in trials.columns:
        latency = trials["trial_response_time"] - trials["start_time"]
        trials = trials[~(latency < LICK_LATENCY_MIN).fillna(False)]

    counts = trials["image_name"].value_counts()
    if len(counts) < 2 or counts.min() < MIN_TRIALS_PER_IMAGE:
        print(f"[{session_id}] 可用图片数或 trial 数不足，跳过")
        return None

    unit_master = pd.read_csv(OUTPUT_DIR / "unit_master_table.csv", index_col="unit_id")
    sess_units = unit_master[
        (unit_master["ecephys_session_id"] == session_id)
        & (unit_master["structure_acronym"] == STRUCTURE)
    ]
    unit_ids = [u for u in sess_units.index.tolist() if u in spike_times]
    if len(unit_ids) < MIN_UNITS:
        print(f"[{session_id}] {STRUCTURE} 神经元不足({len(unit_ids)})，跳过")
        return None

    event_times = trials["start_time"].values
    n_trials, n_units = len(trials), len(unit_ids)
    early = np.zeros((n_trials, n_units))
    late = np.zeros((n_trials, n_units))
    for j, uid in enumerate(unit_ids):
        st = spike_times[uid]
        lo_e = np.searchsorted(st, event_times + EARLY_WINDOW[0])
        hi_e = np.searchsorted(st, event_times + EARLY_WINDOW[1])
        lo_l = np.searchsorted(st, event_times + LATE_WINDOW[0])
        hi_l = np.searchsorted(st, event_times + LATE_WINDOW[1])
        early[:, j] = hi_e - lo_e
        late[:, j] = hi_l - lo_l

    return dict(early=early, late=late,
                labels=trials["image_name"].values,
                unit_ids=unit_ids,
                units_meta=sess_units.loc[unit_ids],
                session_id=session_id)


# ============================================================
# Step 2: 单变量判别力（向量化 ANOVA F）+ 标签打乱 null
# ============================================================

def anova_f_matrix(X, labels):
    """对计数矩阵 X (n_trials × n_units) 的每一列，按 labels 分组算单因素
    ANOVA 的 F 统计量（向量化，一次算完所有神经元）。"""
    groups = np.unique(labels)
    k = len(groups)
    n = X.shape[0]
    grand_mean = X.mean(axis=0)
    ssb = np.zeros(X.shape[1])
    ssw = np.zeros(X.shape[1])
    for g in groups:
        Xg = X[labels == g]
        ng = Xg.shape[0]
        mean_g = Xg.mean(axis=0)
        ssb += ng * (mean_g - grand_mean) ** 2
        ssw += ((Xg - mean_g) ** 2).sum(axis=0)
    df_between, df_within = k - 1, n - k
    with np.errstate(divide="ignore", invalid="ignore"):
        F = (ssb / df_between) / (ssw / df_within)
    return F


def selectivity_scores(X, labels, n_shuffles=N_NULL_SHUFFLES, rng=None):
    """返回 (F_real, delta_F, p_per_unit)。delta_F = F_real − mean(F_null)，
    即超出标签打乱机会水平的判别力；p 为经验 p（+1 校正）。"""
    if rng is None:
        rng = np.random.default_rng(RANDOM_STATE)
    F_real = anova_f_matrix(X, labels)
    null_F = np.empty((n_shuffles, X.shape[1]))
    for b in range(n_shuffles):
        null_F[b] = anova_f_matrix(X, rng.permutation(labels))
    delta = F_real - null_F.mean(axis=0)
    p = (np.sum(null_F >= F_real, axis=0) + 1) / (n_shuffles + 1)
    return F_real, delta, p


def bh_fdr_mask(pvals, q=FDR_Q):
    """Benjamini-Hochberg：返回通过 FDR 校正的布尔掩码。"""
    pvals = np.asarray(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    thresh = q * (np.arange(1, len(pvals) + 1) / len(pvals))
    passed = ranked <= thresh
    if not passed.any():
        return np.zeros(len(pvals), dtype=bool)
    cutoff = np.max(np.where(passed))
    mask = np.zeros(len(pvals), dtype=bool)
    mask[order[:cutoff + 1]] = True
    return mask


# ============================================================
# Step 3: 单 session 分析主流程
# ============================================================

def analyze_session(session_id, verbose=True):
    """产出一个 session 的逐神经元贡献分表（DataFrame）。"""
    feats = build_count_matrices(session_id)
    if feats is None:
        return None

    rng = np.random.default_rng(RANDOM_STATE)
    F_e, d_e, p_e = selectivity_scores(feats["early"], feats["labels"], rng=rng)
    F_l, d_l, p_l = selectivity_scores(feats["late"], feats["labels"], rng=rng)

    df = feats["units_meta"][
        ["waveform_class", "dorsal_ventral_ccf_coordinate", "firing_rate", "snr"]
    ].copy()
    df["session_id"] = session_id
    df["F_early"], df["deltaF_early"], df["p_early"] = F_e, d_e, p_e
    df["F_late"], df["deltaF_late"], df["p_late"] = F_l, d_l, p_l
    df["sig_late"] = bh_fdr_mask(p_l)
    # "晚期新募集"的工作定义：晚期显著(FDR过) 且 早期不显著(裸p>0.05)
    df["late_emerging"] = df["sig_late"] & (p_e > 0.05)
    df.index.name = "unit_id"

    if verbose:
        n_sig = int(df["sig_late"].sum())
        n_emg = int(df["late_emerging"].sum())
        print(f"[{session_id}] n_units={len(df)}, "
              f"晚期显著 {n_sig} ({100*n_sig/len(df):.0f}%), "
              f"其中晚期新募集 {n_emg} ({100*n_emg/max(n_sig,1):.0f}% of sig)")
    return df


# ============================================================
# Step 4: 单 session 三联图
# ============================================================

def plot_session(df, save_path=None):
    """(a) 早期 vs 晚期判别力散点（换批 or 延续一目了然）
    (b) 晚期判别力 vs 深度（反馈假说的层位检验，深度代理）
    (c) RS vs FS 的晚期判别力分布（局部环路假说）"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    ax = axes[0]
    for wc, marker in [("RS", "o"), ("FS", "^")]:
        sub = df[df["waveform_class"] == wc]
        ax.scatter(sub["F_early"], sub["F_late"], s=25, alpha=0.6,
                   marker=marker, label=f"{wc} (n={len(sub)})")
    lim = [0, np.nanmax([df["F_early"].max(), df["F_late"].max()]) * 1.05]
    ax.plot(lim, lim, "k:", lw=1)
    ax.set_xlabel("F (early 20-60ms)"); ax.set_ylabel("F (late 60-100ms)")
    ax.set_title("(a) early vs late selectivity")
    ax.legend()

    ax = axes[1]
    for wc, marker in [("RS", "o"), ("FS", "^")]:
        sub = df[df["waveform_class"] == wc]
        ax.scatter(sub["dorsal_ventral_ccf_coordinate"], sub["deltaF_late"],
                   s=25, alpha=0.6, marker=marker, label=wc)
    valid = df.dropna(subset=["dorsal_ventral_ccf_coordinate", "deltaF_late"])
    if len(valid) >= 10:
        rho, p = _stats.spearmanr(valid["dorsal_ventral_ccf_coordinate"],
                                  valid["deltaF_late"])
        ax.set_title(f"(b) depth proxy vs late contrib (rho={rho:+.2f}, p={p:.3f})")
    else:
        ax.set_title("(b) depth proxy vs late contrib")
    ax.axhline(0, color="gray", ls=":", lw=1)
    ax.set_xlabel("dorsal-ventral CCF (µm)"); ax.set_ylabel("delta F (late)")
    ax.legend()

    ax = axes[2]
    data = [df[df["waveform_class"] == wc]["deltaF_late"].dropna() for wc in ["RS", "FS"]]
    ax.boxplot(data, tick_labels=["RS", "FS"], showfliers=False)
    if all(len(d) >= 5 for d in data):
        u = _stats.mannwhitneyu(*data)
        ax.set_title(f"(c) late contrib by waveform (MWU p={u.pvalue:.3f})")
    else:
        ax.set_title("(c) late contrib by waveform")
    ax.set_ylabel("delta F (late)")

    sid = df["session_id"].iloc[0]
    fig.suptitle(f"session {sid} — late-window contributors")
    fig.tight_layout()
    if save_path is None:
        save_path = FIG_DIR / f"{sid}_late_contrib.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"已保存: {save_path}")
    return save_path


def run_single_session(session_id=SESSION_ID):
    df = analyze_session(session_id)
    if df is None:
        return None
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = FIG_DIR / f"{session_id}_late_contrib.csv"
    df.to_csv(csv_path)
    print(f"已保存: {csv_path}")
    plot_session(df)
    return df


# ============================================================
# Step 5: 队列版（n=14 老名单原型 → 全队列）
# ============================================================

# n=14 老队列（Qi 周报的最终名单，7 Fam + 7 Nov，均 wt/wt）
COHORT_14 = {
    "Familiar": [1119946360, 1099598937, 1065449881, 1055221968,
                 1067588044, 1062755779, 1081090969],
    "Novel":    [1120251466, 1104297538, 1081431006, 1044594870,
                 1065908084, 1117148442, 1109889304],
}


def _run_tag():
    from datetime import datetime
    return datetime.now().strftime("%Y%m%d_%H%M")


def run_cohort(session_ids=None):
    """逐 session 跑 analyze_session，合并成长表 + 打印 session 级统计。

    统计纪律：深度/RS-FS 的检验先在每个 session 内部算（rho、MWU），
    再对 14 个 session 的统计量做汇总（中位数 + 符号一致性），
    避免把神经元当独立样本造成的伪重复。合并长表仅作分布展示。
    """
    if session_ids is None:
        session_ids = COHORT_14["Familiar"] + COHORT_14["Novel"]

    dfs, sess_stats = [], []
    for sid in session_ids:
        df = analyze_session(sid)
        if df is None:
            continue
        dfs.append(df)

        valid = df.dropna(subset=["dorsal_ventral_ccf_coordinate", "deltaF_late"])
        rho, p_depth = (_stats.spearmanr(valid["dorsal_ventral_ccf_coordinate"],
                                         valid["deltaF_late"])
                        if len(valid) >= 10 else (np.nan, np.nan))
        rs = df[df["waveform_class"] == "RS"]["deltaF_late"].dropna()
        fs = df[df["waveform_class"] == "FS"]["deltaF_late"].dropna()
        p_wf = (_stats.mannwhitneyu(rs, fs).pvalue
                if len(rs) >= 5 and len(fs) >= 5 else np.nan)
        sess_stats.append(dict(
            session_id=sid, n_units=len(df),
            frac_late_sig=df["sig_late"].mean(),
            frac_late_emerging_of_sig=(df["late_emerging"].sum()
                                       / max(df["sig_late"].sum(), 1)),
            depth_rho=rho, depth_p=p_depth, wf_mwu_p=p_wf,
            rs_median=rs.median(), fs_median=fs.median()))

    df_all = pd.concat(dfs)
    stats = pd.DataFrame(sess_stats)
    tag = _run_tag()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    csv_all = FIG_DIR / f"cohort_units_{tag}.csv"
    csv_stats = FIG_DIR / f"cohort_stats_{tag}.csv"
    df_all.to_csv(csv_all)
    stats.to_csv(csv_stats, index=False)
    print(f"\n已保存: {csv_all}\n已保存: {csv_stats}")

    _print_cohort_stats(stats)
    plot_cohort(df_all, stats, tag)
    return df_all, stats


def _print_cohort_stats(stats):
    print("\n" + "=" * 60)
    print(f"队列统计（session 为统计单位，n={len(stats)}）")
    print("=" * 60)
    print(f"晚期显著神经元占比: 中位 {100*stats['frac_late_sig'].median():.0f}%")
    print(f"晚期新募集占显著者比例: 中位 {100*stats['frac_late_emerging_of_sig'].median():.0f}%")
    v = stats.dropna(subset=["depth_rho"])
    w = _stats.wilcoxon(v["depth_rho"])
    print(f"深度 rho: 中位 {v['depth_rho'].median():+.3f}, "
          f"{int((v['depth_rho']>0).sum())}/{len(v)} 为正, "
          f"Wilcoxon vs 0: p={w.pvalue:.4f}")
    v2 = stats.dropna(subset=["rs_median", "fs_median"])
    diff = v2["fs_median"] - v2["rs_median"]
    w2 = _stats.wilcoxon(diff)
    print(f"FS−RS 晚期贡献差: 中位 {diff.median():+.3f}, "
          f"{int((diff>0).sum())}/{len(v2)} 为正, Wilcoxon: p={w2.pvalue:.4f}")


def plot_cohort(df_all, stats, tag):
    """队列三联图：合并神经元的早晚期散点、session 级深度 rho、session 级 FS−RS。"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    ax = axes[0]
    for wc, marker in [("RS", "o"), ("FS", "^")]:
        sub = df_all[df_all["waveform_class"] == wc]
        ax.scatter(sub["F_early"], sub["F_late"], s=6, alpha=0.25,
                   marker=marker, label=f"{wc} (n={len(sub)})")
    lim = [0, np.nanpercentile(df_all[["F_early", "F_late"]].values, 99)]
    ax.plot(lim, lim, "k:", lw=1)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("F (early)"); ax.set_ylabel("F (late)")
    ax.set_title("(a) all units, early vs late"); ax.legend(markerscale=3)

    ax = axes[1]
    v = stats.dropna(subset=["depth_rho"])
    ax.bar(range(len(v)), v.sort_values("depth_rho")["depth_rho"].values)
    ax.axhline(0, color="gray", ls=":", lw=1)
    ax.set_xlabel("session (sorted)"); ax.set_ylabel("Spearman rho")
    ax.set_title(f"(b) per-session depth trend "
                 f"({int((v['depth_rho']>0).sum())}/{len(v)} positive)")

    ax = axes[2]
    v2 = stats.dropna(subset=["rs_median", "fs_median"])
    diff = (v2["fs_median"] - v2["rs_median"]).sort_values()
    ax.bar(range(len(diff)), diff.values)
    ax.axhline(0, color="gray", ls=":", lw=1)
    ax.set_xlabel("session (sorted)"); ax.set_ylabel("FS − RS median deltaF")
    ax.set_title(f"(c) per-session FS−RS ({int((diff>0).sum())}/{len(diff)} positive)")

    fig.tight_layout()
    out = FIG_DIR / f"cohort_summary_{tag}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"已保存: {out}")


# ============================================================
# 入口
# ============================================================

if __name__ == "__main__":
    # 单 session 原型（登录节点可跑，秒级；已完成：1044385384 通过）：
    # run_single_session()

    # n=14 队列原型（sbatch）：
    run_cohort()
