"""Familiar vs Novel 组间对比图（基于已跑完的 spacetime 曲线，纯画图不碰原始数据）。

输入：spacetime_figures/ 下的 {sid}_spacetime_curves.csv（14 个）+ session_manifest.csv
输出：spacetime_figures/fam_novel_curves_<tag>.png
  上图：identity，每脑区 Fam(实线) vs Novel(虚线) 的跨 session 中位曲线
  下图：change，同上
仅展示神经元数足够、脑区覆盖齐的 session-脑区组合（管线本身已保证）。
"""
import glob
import os
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_DIR = os.environ.get("SPACETIME_FIGDIR",
                         "/data2/lishuhua/vbn_output/spacetime_figures")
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
print(curves.groupby("condition")["session_id"].nunique())

CHANCE = {"identity": 0.125, "change": 0.5}
tag = datetime.now().strftime("%Y%m%d_%H%M")

fig, axes = plt.subplots(2, len(REGION_ORDER), figsize=(3.2 * len(REGION_ORDER), 7),
                         sharex=True)
for col, region in enumerate(REGION_ORDER):
    for row, target in enumerate(["identity", "change"]):
        ax = axes[row, col]
        d = curves[(curves.region == region) & (curves.target == target)]
        for c, ls, color in [("Familiar", "-", "tab:blue"), ("Novel", "--", "tab:red")]:
            dc = d[d.condition == c]
            if dc.empty:
                continue
            med = dc.groupby("t_ms")["acc"].median()
            ax.plot(med.index, med.values, ls=ls, color=color,
                    label=f"{c} (n={dc.session_id.nunique()})")
        ax.axhline(CHANCE[target], color="gray", lw=0.8, ls=":")
        n_fam = d[d.condition == "Familiar"].session_id.nunique()
        n_nov = d[d.condition == "Novel"].session_id.nunique()
        ax.set_title(f"{region} (F{n_fam}/N{n_nov})", fontsize=10)
        if col == 0:
            ax.set_ylabel(f"{target}\nmedian acc", fontsize=9)
        if row == 1:
            ax.set_xlabel("time (ms)", fontsize=9)
        ax.legend(fontsize=7, loc="best", framealpha=0.6)
        ax.tick_params(labelsize=8)

n_tot = curves.session_id.nunique()
fig.suptitle(f"Familiar vs Novel: spacetime decoding curves (n={n_tot} sessions)", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.96])
out = os.path.join(FIG_DIR, f"fam_novel_curves_{tag}.png")
fig.savefig(out, dpi=150)
print("saved:", out)
