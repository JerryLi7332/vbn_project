"""现有 V1 TGM 的二次定量分析，不重新拟合解码器。"""

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from vbn_extraction import OUTPUT_DIR

TGM_DIR = OUTPUT_DIR / os.environ.get(
    "TGM_DIR", "temporal_generalization_VISp_allunits")
OUT_DIR = Path(os.environ["TGM_QUANT_OUTDIR"]) if os.environ.get(
    "TGM_QUANT_OUTDIR") else TGM_DIR / "quantitative_analysis"
# 早晚不对称使用 late→early 减去 early→late；正值表示晚训早测更强。
ANCHORS = [(80, 150), (100, 150), (80, 110)]
MIN_DIAG_ABOVE_CHANCE = {"identity": 0.02, "change": 0.02}
MIN_DIAG_ABOVE_CHANCE_CURRENT = 0.02


def normalized_matrix(matrix, chance):
    # G = (跨时间准确率 - chance) / (训练窗对角线准确率 - chance)。
    # G=1 表示与训练窗自身相同，G=0 等于 chance；低对角线窗不参与，
    # 防止分母过小放大噪声。identity/change 分别使用各自的 chance。
    diag = np.diag(matrix)
    denominator = diag - chance
    ratio = (matrix - chance) / denominator[:, None]
    ratio[denominator < MIN_DIAG_ABOVE_CHANCE_CURRENT] = np.nan
    return ratio


def contiguous_width(row, train_idx, chance):
    # 阈值 = chance + 0.5 ×（训练窗对角线 - chance）。
    # 只统计对角线左右连续超过阈值的区间，排除不相连的晚期孤立波动。
    threshold = chance + 0.5 * (row[train_idx] - chance)
    above = row > threshold
    if not above[train_idx]:
        return np.nan
    left = train_idx
    right = train_idx
    while left > 0 and above[left - 1]:
        left -= 1
    while right + 1 < len(row) and above[right + 1]:
        right += 1
    return (right - left) * 10.0


def best_train_offsets(matrix, times, chance):
    # 每个测试窗寻找原始准确率最高的训练窗。
    # 正偏移 = 较晚训练更优，负偏移 = 较早训练更优，零 = 同期训练最佳。
    offsets = np.full(len(times), np.nan)
    best_times = np.full(len(times), np.nan)
    eligible = np.diag(matrix) - chance >= MIN_DIAG_ABOVE_CHANCE_CURRENT
    for test_idx in range(len(times)):
        if not eligible.any():
            continue
        scores = np.where(eligible, matrix[:, test_idx], -np.inf)
        best = int(np.argmax(scores))
        offsets[test_idx] = times[best] - times[test_idx]
        best_times[test_idx] = times[best]
    return offsets, best_times


def session_metrics(matrix, times, chance):
    ratio = normalized_matrix(matrix, chance)
    diag = np.diag(matrix)
    width = np.array([contiguous_width(matrix[i], i, chance)
                      if diag[i] - chance >= MIN_DIAG_ABOVE_CHANCE_CURRENT else np.nan
                      for i in range(len(times))])
    offsets, best_times = best_train_offsets(matrix, times, chance)
    # 将矩阵按 test−train 时间差折叠，先在 session 内取均值，再做队列统计。
    lag_rows = []
    for lag_idx in range(-len(times) + 1, len(times)):
        if lag_idx >= 0:
            train_idx = np.arange(len(times) - lag_idx)
            test_idx = train_idx + lag_idx
        else:
            test_idx = np.arange(len(times) + lag_idx)
            train_idx = test_idx - lag_idx
        raw = matrix[train_idx, test_idx]
        norm = ratio[train_idx, test_idx]
        lag_rows.append(dict(lag_ms=lag_idx * 10.0,
                             raw=np.nanmean(raw), normalized=np.nanmean(norm),
                             n_raw=np.isfinite(raw).sum(),
                             n_normalized=np.isfinite(norm).sum()))
    # 早晚不对称指数：raw = A(late,early) − A(early,late)。
    # normalized 使用对应的 G 值相减，控制两个训练窗的对角线强度。
    asym_rows = []
    for early, late in ANCHORS:
        i = int(np.argmin(abs(times - early)))
        j = int(np.argmin(abs(times - late)))
        raw_diff = matrix[j, i] - matrix[i, j]
        norm_diff = ratio[j, i] - ratio[i, j]
        asym_rows.append(dict(early_ms=times[i], late_ms=times[j],
                              raw_asymmetry=raw_diff,
                              normalized_asymmetry=norm_diff))
    return (pd.DataFrame(dict(train_ms=times, diagonal=diag,
                              generalization_width_ms=width)),
            pd.DataFrame(lag_rows),
            pd.DataFrame(dict(test_ms=times, best_train_ms=best_times,
                              best_train_offset_ms=offsets)),
            pd.DataFrame(asym_rows))


def cohort_summary(session_df, columns):
    rows = []
    keys = [c for c in ["train_ms", "test_ms", "lag_ms", "early_ms", "late_ms"]
            if c in session_df]
    grouper = keys[0] if len(keys) == 1 else keys
    for key, sub in session_df.groupby(grouper):
        row = dict(zip(keys, key if isinstance(key, tuple) else [key]))
        row["n_sessions"] = sub.session_id.nunique()
        for col in columns:
            values = sub[col].dropna()
            row[f"{col}_median"] = values.median()
            row[f"{col}_mean"] = values.mean()
            row[f"{col}_q25"] = values.quantile(0.25)
            row[f"{col}_q75"] = values.quantile(0.75)
        rows.append(row)
    return pd.DataFrame(rows)


def signed_test(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not len(values) or np.allclose(values, 0):
        return np.nan
    return wilcoxon(values).pvalue


def plot_target(tables, target, chance):
    train = tables["train"]
    lag = tables["lag"]
    best = tables["best"]
    med_train = cohort_summary(train, ["diagonal", "generalization_width_ms"])
    med_lag = cohort_summary(lag, ["raw", "normalized"])
    med_best = cohort_summary(best, ["best_train_offset_ms"])

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    ax = axes[0, 0]
    ax.plot(med_lag.lag_ms, med_lag.raw_median, marker="o", label="median")
    ax.fill_between(med_lag.lag_ms, med_lag.raw_q25, med_lag.raw_q75, alpha=0.2)
    ax.axhline(chance, color="gray", ls="--", lw=1)
    ax.set(xlabel="test − train time (ms)", ylabel="accuracy",
           title="Generalization by temporal distance")

    ax = axes[0, 1]
    ax.plot(med_lag.lag_ms, med_lag.normalized_median, marker="o")
    ax.fill_between(med_lag.lag_ms, med_lag.normalized_q25,
                    med_lag.normalized_q75, alpha=0.2)
    ax.axhline(1, color="gray", ls="--", lw=1)
    ax.axhline(0, color="gray", ls=":", lw=1)
    ax.set(xlabel="test − train time (ms)", ylabel="source-diagonal ratio",
           title="Normalized generalization")

    ax = axes[1, 0]
    ax.plot(med_train.train_ms, med_train.generalization_width_ms_median,
            marker="o")
    ax.fill_between(med_train.train_ms, med_train.generalization_width_ms_q25,
                    med_train.generalization_width_ms_q75, alpha=0.2)
    ax.set(xlabel="train time (ms)", ylabel="contiguous half-max width (ms)",
           title="Generalization width")

    ax = axes[1, 1]
    ax.plot(med_best.test_ms, med_best.best_train_offset_ms_median, marker="o")
    ax.fill_between(med_best.test_ms, med_best.best_train_offset_ms_q25,
                    med_best.best_train_offset_ms_q75, alpha=0.2)
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.set(xlabel="test time (ms)", ylabel="best train − test time (ms)",
           title="Best training-time offset")
    fig.suptitle(f"V1 all-units TGM quantitative analysis: {target}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{target}_quantitative_summary.png", dpi=160)
    plt.close(fig)


def main():
    global MIN_DIAG_ABOVE_CHANCE_CURRENT
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    targets = os.environ.get("TGM_TARGETS", "identity,change").split(",")
    for target in targets:
        chance = {"identity": 0.125, "change": 0.5}[target]
        MIN_DIAG_ABOVE_CHANCE_CURRENT = MIN_DIAG_ABOVE_CHANCE[target]
        data = np.load(TGM_DIR / f"cohort_{target}_matrices.npz")
        matrices, times, session_ids = data["matrices"], data["times_ms"], data["session_ids"]
        tables = {name: [] for name in ["train", "lag", "best", "asymmetry"]}
        for session_id, matrix in zip(session_ids, matrices):
            results = session_metrics(matrix, times, chance)
            for name, table in zip(tables, results):
                table.insert(0, "session_id", session_id)
                tables[name].append(table)
        tables = {name: pd.concat(parts, ignore_index=True)
                  for name, parts in tables.items()}
        for name, table in tables.items():
            table.to_csv(OUT_DIR / f"{target}_{name}_per_session.csv", index=False)
        cohort_summary(tables["train"], ["diagonal", "generalization_width_ms"]).to_csv(
            OUT_DIR / f"{target}_train_cohort.csv", index=False)
        cohort_summary(tables["lag"], ["raw", "normalized"]).to_csv(
            OUT_DIR / f"{target}_lag_cohort.csv", index=False)
        cohort_summary(tables["best"], ["best_train_offset_ms"]).to_csv(
            OUT_DIR / f"{target}_best_cohort.csv", index=False)
        asym = tables["asymmetry"].copy()
        stats = []
        for (early, late), sub in asym.groupby(["early_ms", "late_ms"]):
            stats.append(dict(early_ms=early, late_ms=late,
                              raw_median=sub.raw_asymmetry.median(),
                              raw_positive_n=(sub.raw_asymmetry > 0).sum(),
                              raw_p=signed_test(sub.raw_asymmetry),
                              normalized_median=sub.normalized_asymmetry.median(),
                              normalized_positive_n=(sub.normalized_asymmetry > 0).sum(),
                              normalized_p=signed_test(sub.normalized_asymmetry),
                              n_sessions=sub.session_id.nunique()))
        pd.DataFrame(stats).to_csv(OUT_DIR / f"{target}_asymmetry_stats.csv", index=False)
        plot_target(tables, target, chance)
        print(f"完成 {target}: {len(session_ids)} session", flush=True)
    print(f"输出目录: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
