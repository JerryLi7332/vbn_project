from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from spacetime_decoding import REGION_COLORS

ORIGINAL = Path("/data2/lishuhua/vbn_output")
BALANCED = ORIGINAL
REGIONS = ["VISp", "LGd", "LP", "CA1", "CA3", "DG"]

identity_cum = pd.read_csv(
    ORIGINAL / "spacetime_figures_n36_cum_allunits/cohort_curves_20261216_1901.csv")
identity_sli = pd.read_csv(
    ORIGINAL / "spacetime_figures_n36_slide_allunits/cohort_curves_20261218_0121.csv")
change_cum = pd.read_csv(
    BALANCED / "spacetime_figures_n36_cum_allunits_change_balanced/cohort_curves_20261224_0125.csv")
change_sli = pd.read_csv(
    BALANCED / "spacetime_figures_n36_slide_allunits_change_balanced/cohort_curves_20261224_0124.csv")

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
panels = [
    (axes[0], identity_cum, identity_sli, "identity", 0.125,
     "identity decoding, original training"),
    (axes[1], change_cum, change_sli, "change", 0.5,
     "change decoding, balanced training"),
]
for ax, cum, sli, target, chance, title in panels:
    for region in REGIONS:
        for df, linestyle in [(cum, "-"), (sli, "--")]:
            sub = df[(df["target"] == target) & (df["region"] == region)].copy()
            sub["t_ms"] = sub["t_ms"].round(3)
            median = sub.groupby("t_ms")["acc"].median()
            ax.plot(median.index, median.values, linestyle=linestyle, lw=1.8,
                    color=REGION_COLORS[region])
    ax.axhline(chance, color="gray", ls=":", lw=1)
    ax.set(xlim=(0, 250), xlabel="time (ms)", ylabel="median accuracy", title=title)

style_handles = [
    plt.Line2D([], [], color="black", ls="-", label="cumulative, all units"),
    plt.Line2D([], [], color="black", ls="--", label="sliding, all units"),
]
region_handles = [
    plt.Line2D([], [], color=REGION_COLORS[region], label=region)
    for region in REGIONS
]
fig.legend(handles=style_handles + region_handles,
           loc="center left", bbox_to_anchor=(0.855, 0.5))
fig.suptitle(
    "All-units temporal decoding: cumulative (solid) vs sliding (dashed), cross-session median",
    fontsize=13,
)
fig.tight_layout(rect=(0, 0, 0.84, 0.93))
out = ROOT / "graphs/(cumAll)vs(sliAll+Bal)_identity_change_median_curves.png"
fig.savefig(out, dpi=200)
print(out)
