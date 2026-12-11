"""绘制 n=36 完整结果的逐 session 曲线图（identity 一张 / change 一张）。
用法：python plot_persession_n36.py <cohort_curves_csv> <输出前缀> [x_max_ms]
例：  python plot_persession_n36.py cohort_curves_xxx.csv "(cum)" 250
      python plot_persession_n36.py cohort_curves_yyy.csv "(sli)" 240
输出到 graphs/ 目录：{前缀}persession_{identity,change}_n36.png"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import math
import sys

CSV = sys.argv[1]
PREFIX = sys.argv[2] if len(sys.argv) > 2 else ""
X_MAX = float(sys.argv[3]) if len(sys.argv) > 3 else 250
WIN_LABEL = sys.argv[4] if len(sys.argv) > 4 else "cumulative"
OUT_DIR = "/data3/users/lishuhua/vbn_project/graphs"

df = pd.read_csv(CSV)
df["t_ms"] = df["t_ms"].round(3)

# 脑区固定配色（与队列图默认 tab10 顺序一致，保证跨图一致）
regions = sorted(df["region"].unique())
colors = {r: plt.get_cmap("tab10")(i) for i, r in enumerate(regions)}

sessions = sorted(df["session_id"].unique())
n = len(sessions)
ncol = 6
nrow = math.ceil(n / ncol)

for target, chance in [("identity", 0.125), ("change", 0.5)]:
    sub_t = df[df["target"] == target]
    fig, axes = plt.subplots(nrow, ncol, figsize=(3 * ncol, 2.4 * nrow),
                             sharex=True, sharey=True)
    for ax, sid in zip(axes.ravel(), sessions):
        sub = sub_t[sub_t["session_id"] == sid]
        present = []
        for region, grp in sub.groupby("region"):
            grp = grp.sort_values("t_ms")
            ax.plot(grp["t_ms"], grp["acc"], lw=1.2, color=colors[region])
            present.append(region)
        ax.axhline(chance, color="gray", ls="--", lw=0.8)
        ax.set_title(f"{sid} (n={len(present)})", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.set_xlim(0, X_MAX)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    # 统一图例
    handles = [plt.Line2D([], [], color=colors[r], label=r) for r in regions]
    fig.legend(handles=handles, loc="lower center", ncol=len(regions),
               fontsize=8, frameon=False)
    fig.suptitle(f"{target} decoding per session ({WIN_LABEL} windows, n={n})",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    out = f"{OUT_DIR}/{PREFIX}persession_{target}_n36.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("已保存:", out)
