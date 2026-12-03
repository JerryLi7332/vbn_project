"""LP vs LGd 示意图（PPT 用）：解剖环路 + 率匹配后的"率/信息解离"。
输出: /data2/lishuhua/vbn_output/spacetime_figures/lp_vs_lgd_schematic.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

plt.rcParams["font.size"] = 11

fig = plt.figure(figsize=(13.5, 6))
gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1], wspace=0.12)

# ---------- 左：解剖环路示意 ----------
ax = fig.add_subplot(gs[0])
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
ax.set_title("Two types of thalamic nuclei", fontsize=12, pad=10)

def box(x, y, w, h, text, fc, fs=9.5, weight="bold"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
                                fc=fc, ec="black", lw=1.2))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center",
            fontsize=fs, weight=weight)

def arrow(x1, y1, x2, y2, style="-", color="black", lw=1.6):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=15, lw=lw, color=color,
                                 linestyle=style))

box(0.3, 0.8, 2.2, 1.2, "Retina", "#eeeeee", weight="normal")
box(3.2, 0.8, 3.2, 1.3, "LGd\nfirst-order relay", "#cfe2f3")
box(3.2, 6.6, 3.2, 1.6, "LP\nhigher-order\n(pulvinar homolog)", "#f9cb9c")
box(7.2, 3.6, 2.6, 1.6, "Visual cortex\nV1 + higher areas", "#d9ead3")

arrow(2.55, 1.45, 3.15, 1.45)                        # retina -> LGd
arrow(6.45, 1.9, 7.5, 3.55)                          # LGd -> cortex
arrow(6.45, 7.2, 7.35, 5.3)                          # LP -> cortex
arrow(8.0, 5.25, 6.3, 7.4, color="#990000")          # cortex L5 -> LP
arrow(7.25, 5.25, 5.7, 6.55, style="--", color="#b45f06")  # cortex L6 -| LP

ax.text(5.1, 2.75, "feedforward relay:\n\"what image is this\"",
        fontsize=8.5, color="#1155cc")
ax.text(6.6, 8.8, "cortico-thalamic loop:\nexpectation meets input",
        fontsize=8.5, color="#990000")
ax.text(0.15, 3.6, "LGd: faithful relay only,\n"
                   "no before/after comparison\n\n"
                   "LP: driven by cortical L5,\n"
                   "modulated by L6; links visual\n"
                   "areas + superior colliculus,\n"
                   "well placed to detect \"changed\"",
        fontsize=9, bbox=dict(fc="#fffde7", ec="#999999"))

# ---------- 右：率匹配后的解离 ----------
ax2 = fig.add_subplot(gs[1])
regions = ["LGd\n(1st-order)", "LP\n(higher-order)", "VISp\n(cortex)"]
rate = [7.1, 5.2, 4.6]
peak = [0.517, 0.576, 0.601]
colors = ["#6fa8dc", "#e69138", "#6aa84f"]
x = np.arange(3)

ax2.bar(x - 0.2, rate, width=0.38, color=colors, alpha=0.45,
        label="matched firing rate (Hz)")
ax2.set_ylabel("firing rate (Hz)", color="#555555")
ax2.set_xticks(x); ax2.set_xticklabels(regions)
ax2.set_ylim(0, 9.5)

ax3 = ax2.twinx()
ax3.bar(x + 0.2, peak, width=0.38, color=colors,
        label="change decoding peak")
ax3.axhline(0.5, color="gray", ls=":", lw=1)
ax3.text(2.45, 0.502, "chance", fontsize=8, color="gray",
         ha="right", va="bottom")
ax3.set_ylabel("change decoding peak (balanced acc)")
ax3.set_ylim(0.45, 0.66)
ax3.set_title("After rate matching: rate and information dissociate",
              fontsize=12)

ax3.annotate("", xy=(1.2, 0.576), xytext=(0.2, 0.517),
             arrowprops=dict(arrowstyle="->", color="black"))
ax3.text(0.72, 0.60, "LP > LGd\npaired p=0.016", ha="center", fontsize=10,
         weight="bold")
ax2.text(0.0, 8.6, "LGd: highest rate,\nlowest information", ha="center",
         fontsize=8.5, color="#1155cc")

h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax3.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5)

fig.suptitle("Change signal in thalamus: LP > LGd, independent of firing rate "
             "(n=14, rate-matched)", fontsize=13, y=0.99)
fig.savefig("/data2/lishuhua/vbn_output/spacetime_figures/lp_vs_lgd_schematic.png",
            dpi=200, bbox_inches="tight")
print("saved")
