"""n=36 扩样的中途预览图（21/36 session）：仿 cohort_summary 版式。

读取 spacetime_figures_n36_slide/ 下现有 per-session 曲线，画：
  左上 identity 中位曲线 / 右上 change 中位曲线
  左下 identity 起跳箱线图 / 右下 change 起跳箱线图
输出 spacetime_figures_n36_slide/preview_<tag>.png（非最终产物，最终由管线自动出 cohort_summary）
"""
import glob
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, "/data3/users/lishuhua/vbn_project")
from spacetime_decoding import onset_latency

FIG_DIR = "/data2/lishuhua/vbn_output/spacetime_figures_n36_slide"
REGION_ORDER = ["LGd", "LP", "VISp", "VISl", "VISrl", "VISal", "VISam", "VISpm",
                "CA1", "CA3", "DG"]
CHANCE = {"identity": 0.125, "change": 0.5}

dfs = [pd.read_csv(f) for f in glob.glob(f"{FIG_DIR}/*_spacetime_curves.csv")]
df = pd.concat(dfs, ignore_index=True)
n_sess = df.session_id.nunique()

lat_rows = []
for (sid, region, target), sub in df.groupby(["session_id", "region", "target"]):
    lat_rows.append(dict(session_id=sid, region=region, target=target,
                         onset_ms=onset_latency(sub)))
lat = pd.DataFrame(lat_rows)

# 与 spacetime_decoding.plot_cohort 完全同款的配色：
# 脑区按字母序（pandas groupby 的顺序）依次取 matplotlib 默认 tab10 循环色
tab10 = plt.get_cmap("tab10")
sorted_regions = sorted(df["region"].unique())
COLOR = {r: tab10(i % 10) for i, r in enumerate(sorted_regions)}

fig, axes = plt.subplots(2, 2, figsize=(13, 8))

for col, target in enumerate(["identity", "change"]):
    ax = axes[0, col]
    for region in sorted_regions:
        d = df[(df.region == region) & (df.target == target)]
        if d.empty:
            continue
        med = d.groupby("t_ms")["acc"].median()
        ax.plot(med.index, med.values, color=COLOR[region], lw=2, label=region)
    ax.axhline(CHANCE[target], color="gray", ls="--", lw=1)
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("median accuracy")
    ax.set_title(f"{target}: cross-session median curves (n={n_sess})")
    ax.legend(fontsize=8)

    ax = axes[1, col]
    data, labels = [], []
    for region in sorted_regions:
        d = lat[(lat.region == region) & (lat.target == target)]["onset_ms"].dropna()
        if len(d):
            data.append(d.values)
            labels.append(f"{region}\n({len(d)})")
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True)
    for i, patch in enumerate(bp["boxes"]):
        region = labels[i].split("\n")[0]
        patch.set_facecolor(COLOR[region]); patch.set_alpha(0.6)
    ax.set_ylabel("onset latency (ms)")
    ax.set_title(f"{target}: onset latency by region (n={n_sess})")
    ax.tick_params(labelsize=8)

fig.suptitle(f"n=36 spacetime decoding — PREVIEW ({n_sess}/36 sessions done)",
             fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
out = f"{FIG_DIR}/preview_{datetime.now().strftime('%Y%m%d_%H%M')}.png"
fig.savefig(out, dpi=150)
print("saved:", out)
