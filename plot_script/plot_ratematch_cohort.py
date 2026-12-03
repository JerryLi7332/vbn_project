"""率匹配重跑的 cohort 汇总图（仿 cohort_summary_20261109_2323.png 风格）。

数据：spacetime_figures_ratematch/cohort_ratematch_{curves,onsets}_20261110_1400.csv
输出：spacetime_figures_ratematch/cohort_ratematch_summary_<tag>.png
  左：change 解码跨 session 中位曲线（LP/LGd/VISp）
  中：起跳潜伏期箱线图（session 为单位）
  右：峰值准确率箱线图（session 为单位）
"""
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RM_DIR = "/data2/lishuhua/vbn_output/spacetime_figures_ratematch"
curves = pd.read_csv(f"{RM_DIR}/cohort_ratematch_curves_20261110_1400.csv")
onsets = pd.read_csv(f"{RM_DIR}/cohort_ratematch_onsets_20261110_1400.csv")

REGIONS = ["LP", "LGd", "VISp"]
COLORS = {"LP": "#e69138", "LGd": "#6fa8dc", "VISp": "#6aa84f"}

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# 左：中位曲线
ax = axes[0]
for r in REGIONS:
    d = curves[curves.region == r]
    med = d.groupby("t_ms")["acc"].median()
    ax.plot(med.index, med.values, color=COLORS[r], lw=2,
            label=f"{r} (n={d.session_id.nunique()})")
ax.axhline(0.5, color="gray", ls=":", lw=1)
ax.text(240, 0.502, "chance", fontsize=8, color="gray", ha="right", va="bottom")
ax.set_xlabel("time (ms)")
ax.set_ylabel("median accuracy")
ax.set_title("change: cross-session median curves (rate-matched)")
ax.legend(fontsize=9)

# 中：起跳潜伏期箱线图
ax = axes[1]
data = [onsets[onsets.region == r]["onset_ms"].dropna() for r in REGIONS]
bp = ax.boxplot(data, labels=REGIONS, patch_artist=True, showfliers=True)
for patch, r in zip(bp["boxes"], REGIONS):
    patch.set_facecolor(COLORS[r]); patch.set_alpha(0.6)
for i, d in enumerate(data):  # 叠加 session 散点
    ax.scatter([i + 1] * len(d) + pd.Series(range(len(d))) * 0, d,
               color="black", s=12, zorder=3, alpha=0.6)
ax.set_ylabel("onset latency (ms)")
ax.set_title("change: onset latency by region (rate-matched)")

# 右：峰值准确率箱线图
ax = axes[2]
data = [onsets[onsets.region == r]["peak_acc"].dropna() for r in REGIONS]
bp = ax.boxplot(data, labels=REGIONS, patch_artist=True, showfliers=True)
for patch, r in zip(bp["boxes"], REGIONS):
    patch.set_facecolor(COLORS[r]); patch.set_alpha(0.6)
for i, d in enumerate(data):
    ax.scatter([i + 1] * len(d), d, color="black", s=12, zorder=3, alpha=0.6)
ax.axhline(0.5, color="gray", ls=":", lw=1)
ax.set_ylabel("peak accuracy")
ax.set_title("change: peak accuracy by region (rate-matched)")

fig.suptitle("Rate-matched cohort summary: change decoding, LP/LGd/VISp (n=14 sessions)",
             fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.94])
out = f"{RM_DIR}/cohort_ratematch_summary_{datetime.now().strftime('%Y%m%d_%H%M')}.png"
fig.savefig(out, dpi=150)
print("saved:", out)
