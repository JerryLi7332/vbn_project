"""pool50 汇总图重画：起跳潜伏期改定义为 half-max 时刻
（准确率从 chance 基线到达峰值一半的首个窗口，覆盖原 cohort_summary 图）。

用法：python plot_script/plot_pool50_halfmax.py
"""
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_DIR = "/data2/lishuhua/vbn_output/spacetime_figures_n36_pool50"
CHANCE = {"identity": 0.125, "change": 0.5}
TARGET_PNG = f"{FIG_DIR}/cohort_summary_20261120_0438.png"  # 覆盖对象

dfs = [pd.read_csv(f) for f in glob.glob(f"{FIG_DIR}/*_spacetime_curves.csv")]
df = pd.concat(dfs, ignore_index=True)
n_sess = df.session_id.nunique()
REGIONS = sorted(df.region.unique())


def halfmax_onset(sub, chance):
    """half-max 起跳：acc 首次达到 chance + (peak - chance)/2 的窗口中心。
    峰不高于 chance 则返回 NaN。"""
    sub = sub.sort_values("t_ms")
    peak = sub["acc"].max()
    if peak <= chance:
        return np.nan
    thr = chance + (peak - chance) / 2
    above = sub[sub["acc"] >= thr]
    return above["t_ms"].iloc[0] if len(above) else np.nan


lat_rows = []
for (sid, region, target), sub in df.groupby(["session_id", "region", "target"]):
    lat_rows.append(dict(session_id=sid, region=region, target=target,
                         onset_ms=halfmax_onset(sub, CHANCE[target])))
lat = pd.DataFrame(lat_rows)

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for j, target in enumerate(["identity", "change"]):
    ax = axes[0, j]
    sub_all = df[df["target"] == target]
    for region, sub in sub_all.groupby("region"):
        med = sub.groupby("t_ms")["acc"].median()
        ax.plot(med.index, med.values, lw=2, label=region)
    ax.axhline(CHANCE[target], color="gray", ls="--", lw=1)
    ax.set_xlabel("time (ms)"); ax.set_ylabel("median accuracy")
    ax.set_title(f"{target}: cross-session median curves (n={n_sess})")
    ax.legend()

    ax = axes[1, j]
    sub = lat[lat["target"] == target]
    data = [sub[sub["region"] == r]["onset_ms"].dropna().values for r in REGIONS]
    ax.boxplot(data, tick_labels=REGIONS, showfliers=True)
    ax.set_ylabel("half-max latency (ms)")
    ax.set_title(f"{target}: half-max latency by region (n={n_sess})")

fig.suptitle("matched-N=50, pooled regions; latency = time to half of peak",
             fontsize=11)
fig.tight_layout()
fig.savefig(TARGET_PNG, dpi=150)
print("overwritten:", TARGET_PNG)

# 附：half-max 潜伏期的数值表（备查）
print(lat.groupby(["region", "target"])["onset_ms"]
        .agg(["count", "median", "mean"]).round(1).to_string())
