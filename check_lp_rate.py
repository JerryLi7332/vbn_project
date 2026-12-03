"""LP 发放率混淆排查（第 1 步：诊断）。

逻辑：spacetime 解码从 unit_master_table 里每脑区随机抽 20 个单元。
如果 LP 的候选单元池整体发放率系统性偏高，"LP change 起跳最早"可能只是
'高率单元 -> 20ms 窗内 spike 计数更满 -> 解码更容易' 的平庸结果。
本脚本：对 14 个 session，按脑区汇总候选单元池的 firing_rate 分布，
并做 LP vs 其他脑区的配对比较（以 session 为单位的符号检验/Wilcoxon 不适用
不同脑区神经元数差异，这里直接看中位数对比 + 每 session 的比值）。
"""
import numpy as np
import pandas as pd

TABLE = "/data2/lishuhua/vbn_output/unit_master_table.csv"
SESSIONS = [1119946360, 1099598937, 1065449881, 1055221968, 1067588044,
            1062755779, 1081090969, 1120251466, 1104297538, 1081431006,
            1044594870, 1065908084, 1117148442, 1109889304]
REGIONS = ["LGd", "LP", "VISp", "VISl", "VISrl", "VISal", "VISam", "VISpm",
           "CA1", "CA3", "DG"]

t = pd.read_csv(TABLE, usecols=["ecephys_session_id", "structure_acronym",
                                "firing_rate"])
t = t[t.ecephys_session_id.isin(SESSIONS)]
# 脑区名可能带后缀（如 DG-mo/DG-po），把 structure_acronym 归并到 11 个大区
def norm_region(s):
    for r in ["DG", "CA1", "CA3"]:
        if s.startswith(r):
            return r
    return s
t["region"] = t.structure_acronym.map(norm_region)
t = t[t.region.isin(REGIONS)]

g = t.groupby("region")["firing_rate"]
summ = g.agg(n_units="size", median_fr="median", mean_fr="mean",
             q75=lambda x: x.quantile(0.75)).round(3)
print("=== 候选单元池发放率（跨 session 汇总）===")
print(summ.to_string())

print("\n=== 逐 session 中位数（Hz）：看 LP 是否在每个 session 内都偏高 ===")
piv = t.groupby(["ecephys_session_id", "region"])["firing_rate"].median().unstack()
cols = [c for c in REGIONS if c in piv.columns]
piv = piv[cols].round(3)
print(piv.to_string())

print("\n=== LP / 同 session 皮层均值（VISp）的比值 ===")
if "VISp" in piv and "LP" in piv:
    ratio = (piv["LP"] / piv["VISp"]).dropna()
    print(ratio.round(3).to_string())
    print(f"比值中位数: {ratio.median():.3f}（>1 说明 LP 单元发放率系统性偏高）")


# ============================================================
# 第 2 步：率匹配重跑（rate-matched decoding）
#
# 原理：抽样时不再随机抽 N_MATCH 个单元，而是强迫各脑区抽出的单元
# 发放率分布与同 session 的 VISp（基准脑区）一致（最近邻匹配）。
# 若率匹配后 LP 的 change 起跳优势仍在 → 平庸解释被拒绝；
# 若消失 → LP 的出众是率假象。
# 只跑 change 解码（被检验的现象就是 change 起跳），三脑区 LP/LGd/VISp。
# 复用 spacetime_decoding 的窗/解码/null/起跳判据，仅替换抽样规则。
# 输出独立目录 spacetime_figures_ratematch/，不与主产物互相覆盖。
# ============================================================

from sklearn.metrics import balanced_accuracy_score

from spacetime_decoding import (
    COHORT_14, MIN_TRIALS_PER_CLASS, MIN_UNITS, N_MATCH, N_MATCH_REPEATS,
    N_NULL_SHUFFLES, OUTPUT_DIR, RANDOM_STATE,
    build_count_tensor, load_filtered_trials, load_session_cache,
    onset_latency, window_centers, _decode_acc, _run_tag,
)

RM_REGIONS = ["LP", "LGd", "VISp"]
REFERENCE_REGION = "VISp"          # 以皮层的率分布为匹配基准
RM_DIR = OUTPUT_DIR / "spacetime_figures_ratematch"


def _region_units_with_rates(session_id, region, spike_times):
    """返回 (unit_ids, rates)，只保留有 spike 记录的单元。"""
    um = pd.read_csv(OUTPUT_DIR / "unit_master_table.csv", index_col="unit_id")
    sess = um[(um["ecephys_session_id"] == session_id)
              & (um["structure_acronym"] == region)]
    sess = sess[sess.index.isin(spike_times)]
    return sess.index.tolist(), sess["firing_rate"].values


def _rate_matched_indices(rates, ref_rates, rng):
    """从 rates 中匹配出与 ref_rates 抽样分布最接近的 N_MATCH 个下标。
    每次重复：从基准池有放回抽 N_MATCH 个目标率，再在本脑区池里做
    无放回最近邻匹配。池子不足 N_MATCH 时返回 None（调用方全用）。"""
    if len(rates) <= N_MATCH:
        return None
    targets = rng.choice(ref_rates, N_MATCH, replace=True)
    order = np.argsort(rates)
    sorted_rates = rates[order]
    chosen, used = [], np.zeros(len(rates), dtype=bool)
    for tr in targets:
        pos = int(np.searchsorted(sorted_rates, tr))
        best, best_d = None, np.inf
        for p in {pos - 1, pos, pos + 1}:
            if 0 <= p < len(rates) and not used[p]:
                d = abs(sorted_rates[p] - tr)
                if d < best_d:
                    best, best_d = p, d
        if best is None:  # 邻近三格都用了，退化为全局最近
            cands = np.where(~used)[0]
            best = cands[np.argmin(np.abs(sorted_rates[cands] - tr))]
        used[best] = True
        chosen.append(order[best])
    return np.array(chosen)


def decode_rate_matched(X, y, rates, ref_rates, rng):
    """与 decode_with_matched_n 同口径，但抽样换成率匹配。"""
    if X.shape[2] <= N_MATCH:
        acc, null95 = _decode_acc(X, y, balanced_accuracy_score, rng)
        return acc, null95, X.shape[2], 1, float(np.mean(rates))
    accs, nulls, mrs = [], [], []
    for _ in range(N_MATCH_REPEATS):
        idx = _rate_matched_indices(rates, ref_rates, rng)
        acc, null95 = _decode_acc(X[:, :, idx], y, balanced_accuracy_score, rng)
        accs.append(acc)
        nulls.append(null95)
        mrs.append(float(np.mean(rates[idx])))
    return (np.mean(accs, axis=0), np.mean(nulls, axis=0),
            N_MATCH, N_MATCH_REPEATS, float(np.mean(mrs)))


def run_ratematch_session(session_id):
    cache = load_session_cache(session_id)
    spike_times = cache["spike_times"]
    trials = load_filtered_trials(cache)
    event_times = trials["start_time"].values
    _, centers = window_centers()
    rng = np.random.default_rng(RANDOM_STATE)

    is_change = trials["is_change"].astype(bool).values
    is_repeat = (trials["image_name"].values
                 == trials["previous_image_name"].values)
    ch_mask = is_change | is_repeat
    y_change = is_change[ch_mask].astype(int)
    if min(np.bincount(y_change)) < MIN_TRIALS_PER_CLASS:
        print(f"[{session_id}] change/repeat trial 不足，跳过", flush=True)
        return pd.DataFrame()

    ref_ids, ref_rates = _region_units_with_rates(
        session_id, REFERENCE_REGION, spike_times)
    if len(ref_ids) < MIN_UNITS:
        print(f"[{session_id}] 基准脑区 {REFERENCE_REGION} 单元不足，跳过",
              flush=True)
        return pd.DataFrame()

    rows = []
    for region in RM_REGIONS:
        unit_ids, rates = _region_units_with_rates(session_id, region,
                                                   spike_times)
        if len(unit_ids) < MIN_UNITS:
            print(f"[{session_id}] {region} 神经元不足({len(unit_ids)})，跳过",
                  flush=True)
            continue
        X = build_count_tensor(spike_times, unit_ids, event_times)
        acc, null95, n_used, n_rep, mean_rate = decode_rate_matched(
            X[:, ch_mask, :], y_change, rates, ref_rates, rng)
        for w in range(len(centers)):
            rows.append(dict(session_id=session_id, region=region,
                             target="change", t_ms=centers[w] * 1000,
                             acc=acc[w], null95=null95[w],
                             n_units=n_used, n_repeats=n_rep,
                             matched_mean_rate=mean_rate))
        print(f"[{session_id}] {region} (率匹配, 均值{mean_rate:.2f}Hz): "
              f"峰值 {acc.max():.3f} @ {centers[acc.argmax()] * 1000:.0f}ms",
              flush=True)

    df = pd.DataFrame(rows)
    RM_DIR.mkdir(parents=True, exist_ok=True)
    out = RM_DIR / f"{session_id}_ratematch_curves.csv"
    df.to_csv(out, index=False)
    print(f"已保存: {out}", flush=True)
    return df


def run_ratematch_cohort():
    session_ids = COHORT_14["Familiar"] + COHORT_14["Novel"]
    dfs = []
    for sid in session_ids:
        existing = RM_DIR / f"{sid}_ratematch_curves.csv"
        if existing.exists():  # session 级断点续跑
            print(f"[{sid}] 已有产物，读取并跳过", flush=True)
            dfs.append(pd.read_csv(existing))
            continue
        try:
            dfs.append(run_ratematch_session(sid))
        except Exception as e:
            print(f"[{sid}] 失败（跳过）: {e}", flush=True)
    df_all = pd.concat([d for d in dfs if not d.empty], ignore_index=True)

    lat_rows = []
    for (sid, region), sub in df_all.groupby(["session_id", "region"]):
        lat_rows.append(dict(session_id=sid, region=region,
                             onset_ms=onset_latency(sub),
                             peak_acc=sub["acc"].max(),
                             peak_ms=sub.loc[sub["acc"].idxmax(), "t_ms"],
                             matched_mean_rate=sub["matched_mean_rate"].iloc[0]))
    lat = pd.DataFrame(lat_rows)

    tag = _run_tag()
    df_all.to_csv(RM_DIR / f"cohort_ratematch_curves_{tag}.csv", index=False)
    lat.to_csv(RM_DIR / f"cohort_ratematch_onsets_{tag}.csv", index=False)

    print("\n===== 率匹配后 cohort 汇总（中位数）=====")
    print(lat.groupby("region").agg(
        n=("onset_ms", "size"), onset_med=("onset_ms", "median"),
        peak_med=("peak_acc", "median"),
        peak_ms_med=("peak_ms", "median"),
        rate_med=("matched_mean_rate", "median")).round(3).to_string())
    print("\n对照（主分析同口径中位数）：LP onset 40ms / peak 0.57；"
          "LGd 50ms / 0.52；VISp 50ms / 0.60")
    return df_all, lat


if __name__ == "__main__":
    import os
    if os.environ.get("RATEMATCH_RUN") == "1":
        run_ratematch_cohort()
    else:
        print("诊断部分见文件上半部；率匹配重跑请用 RATEMATCH_RUN=1（sbatch）。")
