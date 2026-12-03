"""解码管线示意图（PPT/笔记用）：spacetime_decoding 的完整流程。
输出: /data3/users/lishuhua/vbn_project/notes/decoder_pipeline_schematic.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

rng = np.random.default_rng(7)
fig, ax = plt.subplots(figsize=(14, 6.2))
ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")

def box(x, y, w, h, text, fc="#f5f5f5", fs=9, weight="bold"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3",
                                fc=fc, ec="black", lw=1.2))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center",
            fontsize=fs, weight=weight)

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=16, lw=1.8, color="#333333"))

# ---- Step 1: spike raster (trials x time) ----
bx, by, bw, bh = 2, 22, 20, 18
box(bx - 1, by + bh + 1.5, bw + 2, 3.5, "1. spike trains\n(all trials, one region)", "#dbe9f6", fs=9)
for i in range(12):  # 12 trials
    t = rng.uniform(0, 1, rng.integers(3, 9)) * bw
    y = by + 1 + i * (bh - 2) / 11
    ax.scatter(bx + t, np.full_like(t, y), marker="|", s=30,
               color="#1155cc", lw=1.2)
# 滑动窗
for k, sx in enumerate([3, 7, 11]):
    ax.add_patch(Rectangle((bx + sx, by - 0.5), 4, bh + 1, fill=False,
                           ec="#cc0000", lw=1.8))
ax.text(bx + 7, by - 3.2, "20 ms window, 10 ms step\n0-250 ms → 24 windows",
        fontsize=8.5, color="#cc0000", ha="center")

arrow(bx + bw + 1.5, by + bh / 2, bx + bw + 5, by + bh / 2)

# ---- Step 2: count matrix ----
bx2 = 29
box(bx2 - 1, by + bh + 1.5, 17, 3.5, "2. spike-count matrix", "#dbe9f6")
mat = rng.poisson(0.7, (12, 20))
ax.imshow(mat, extent=[bx2, bx2 + 15, by, by + bh], aspect="auto",
          cmap="Blues", vmin=0, vmax=3)
ax.text(bx2 + 7.5, by - 3.2, "trials × neurons (matched-N=20)\nspike count per window",
        fontsize=8.5, ha="center")

arrow(bx2 + 16.5, by + bh / 2, bx2 + 20, by + bh / 2)

# ---- Step 3: LDA + CV ----
bx3 = 51
box(bx3, by + 2, 16, bh - 4,
    "3. LDA decoder\n5-fold cross-validation\n\nlabels:\nidentity (8 images)\nor change vs same-image repeat\n(balanced accuracy)",
    "#fce5cd", fs=8.5)
ax.text(bx3 + 8, by - 3.2, "trained per window,\nper label type", fontsize=8.5, ha="center")

arrow(bx3 + 17.5, by + bh / 2, bx3 + 21, by + bh / 2)

# ---- Step 4: null + curve ----
bx4 = 74
box(bx4 - 1, by + bh + 1.5, 24, 3.5, "4. accuracy curve + shuffle null", "#d9ead3")
xs = np.linspace(0, 250, 24)
acc = 0.125 + 0.38 * np.exp(-((xs - 80) / 35) ** 2) + rng.normal(0, 0.008, 24)
null95 = np.full_like(xs, 0.16)
px, py, pw, ph = bx4 + 1.5, by + 1, 20, bh - 3
ax.plot(px + xs / 250 * pw, py + (acc - 0.1) / 0.45 * ph, lw=2.2, color="#1155cc")
ax.plot(px + xs / 250 * pw, py + (null95 - 0.1) / 0.45 * ph, ls="--",
        color="gray", lw=1.5)
ax.text(px + 15, py + (0.163 - 0.1) / 0.45 * ph, "null 95th pct\n(20 label shuffles)",
        fontsize=7.5, color="gray")
# onset 标记
on = np.where(acc > null95)[0][0]
ax.axvline(px + xs[on] / 250 * pw, color="#cc0000", lw=1.5, ls=":")
ax.text(px + xs[on] / 250 * pw + 0.5, py + 1, "onset:\n1st of 2 consecutive\nwindows > null95",
        fontsize=8, color="#cc0000")
ax.text(px + pw / 2, by - 3.2, "accuracy vs time after stimulus",
        fontsize=8.5, ha="center")

# ---- 底部：统计纪律条 ----
ax.add_patch(FancyBboxPatch((2, 2), 96, 12, boxstyle="round,pad=0.3",
                            fc="#fffde7", ec="#999999"))
ax.text(50, 12.5, "Statistical discipline", fontsize=10, weight="bold",
        ha="center")
ax.text(50, 6.5,
        "matched-N: 20 neurons × 10 repeats per region per session  |  "
        "sessions are the unit of statistics (medians, Wilcoxon / Mann-Whitney)\n"
        "trials: real images only, omissions excluded, lick latency <100 ms excluded  |  "
        "change = change flash vs repeat of the SAME image (chance = 0.5, honest)",
        fontsize=9, ha="center", va="center")

fig.suptitle("Spacetime decoding pipeline (one brain region, one session)",
             fontsize=14)
fig.savefig("/data3/users/lishuhua/vbn_project/notes/decoder_pipeline_schematic.png",
            dpi=200, bbox_inches="tight")
print("saved")
