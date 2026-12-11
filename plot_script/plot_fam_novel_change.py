"""Familiar vs Novel 的 change 解码曲线（单行放大版，纯画图不碰原始数据）。

输入：$SPACETIME_FIGDIR 下的 {sid}_spacetime_curves.csv + session_manifest.csv
输出：fam_novel_change_<tag>.png
  每脑区一格：Familiar(蓝实线) vs Novel(红虚线) 的跨 session 中位 change 曲线，
  浅色带为 25–75% 分位范围；灰虚线为 chance=0.5。
与 plot_fam_novel.py 的差别：只画 change、加 IQR 带，便于单独展示。
"""
import glob
import os
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

FIG_DIR = os.environ.get("SPACETIME_FIGDIR",
                         "/data2/lishuhua/vbn_output/spacetime_figures_n36_slide")
MANIFEST = "/data2/lishuhua/vbn_output/session_manifest.csv"

REGION_ORDER = ["LGd", "LP", "VISp", "VISl", "VISrl", "VISal", "VISam", "VISpm",
                "CA1", "CA3", "DG"]

manifest = pd.read_csv(MANIFEST)
cond = dict(zip(manifest["ecephys_session_id"], manifest["experience_level"]))

frames = []
for f in glob.glob(os.path.join(FIG_DIR, "*_spacetime_curves.csv")):
    df = pd.read_csv(f)
    sid = df["session_id"].iloc[0]
    if sid in cond:
        df["condition"] = cond[sid]
        frames.append(df)
curves = pd.concat(frames, ignore_index=True)
curves = curves[curves.target == "change"]
print(curves.groupby("condition")["session_id"].nunique())

tag = datetime.now().strftime("%Y%m%d_%H%M")
fig, axes = plt.subplots(1, len(REGION_ORDER),
                         figsize=(2.6 * len(REGION_ORDER), 3.6), sharex=True,
                         sharey=True)
for col, region in enumerate(REGION_ORDER):
    ax = axes[col]
    d = curves[curves.region == region]
    for c, ls, color in [("Familiar", "-", "tab:blue"), ("Novel", "--", "tab:red")]:
        dc = d[d.condition == c]
        if dc.empty:
            continue
        g = dc.groupby("t_ms")["acc"]
        med, q25, q75 = g.median(), g.quantile(0.25), g.quantile(0.75)
        ax.plot(med.index, med.values, ls=ls, color=color,
                label=f"{c} (n={dc.session_id.nunique()})")
        ax.fill_between(med.index, q25.values, q75.values, color=color, alpha=0.15,
                        linewidth=0)
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
    n_fam = d[d.condition == "Familiar"].session_id.nunique()
    n_nov = d[d.condition == "Novel"].session_id.nunique()
    ax.set_title(f"{region} (F{n_fam}/N{n_nov})", fontsize=10)
    ax.set_xlabel("time (ms)", fontsize=9)
    if col == 0:
        ax.set_ylabel("change decoding\nmedian acc", fontsize=9)
    ax.legend(fontsize=7, loc="best", framealpha=0.6)
    ax.tick_params(labelsize=8)

n_tot = curves.session_id.nunique()
fig.suptitle(f"Change decoding: Familiar vs Novel (n={n_tot} sessions, matched-N=20)",
             fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.93])
out = os.path.join(FIG_DIR, f"fam_novel_change_{tag}.png")
fig.savefig(out, dpi=150)
print("saved:", out)
