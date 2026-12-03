"""Fam vs Novel 定量检验：以 session 为单位，Mann-Whitney U（两组 session 独立）。

指标（从 per-session 曲线提取，每 session 每脑区每目标一个数）：
  peak_acc      峰值准确率（跨 session 已有 cohort_onsets，但这里直接从曲线算，口径统一）
  late_mean_acc 晚期窗均值：120-250ms 各窗 acc 的均值（捕捉"持续表征"差异）
用法：登录节点秒级，只读 spacetime_figures/ 的曲线 csv。
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

FIG_DIR = os.environ.get("SPACETIME_FIGDIR",
                         "/data2/lishuhua/vbn_output/spacetime_figures")
MANIFEST = "/data2/lishuhua/vbn_output/session_manifest.csv"
LATE_RANGE = (120.0, 250.0)

manifest = pd.read_csv(MANIFEST)
cond = dict(zip(manifest["ecephys_session_id"], manifest["experience_level"]))

frames = []
for f in glob.glob(os.path.join(FIG_DIR, "*_spacetime_curves.csv")):
    df = pd.read_csv(f)
    df["condition"] = cond.get(df["session_id"].iloc[0])
    frames.append(df)
curves = pd.concat(frames, ignore_index=True).dropna(subset=["condition"])

# 每个 session × 脑区 × 目标 提取两个标量指标
rows = []
for (sid, region, target, condition), d in curves.groupby(
        ["session_id", "region", "target", "condition"]):
    d = d.sort_values("t_ms")
    late = d[(d.t_ms >= LATE_RANGE[0]) & (d.t_ms <= LATE_RANGE[1])]
    rows.append(dict(session_id=sid, region=region, target=target,
                     condition=condition,
                     peak_acc=d["acc"].max(),
                     late_mean_acc=late["acc"].mean()))
stats_df = pd.DataFrame(rows)

out_rows = []
for (region, target), d in stats_df.groupby(["region", "target"]):
    fam = d[d.condition == "Familiar"]
    nov = d[d.condition == "Novel"]
    row = dict(region=region, target=target,
               n_fam=len(fam), n_nov=len(nov))
    for metric in ["peak_acc", "late_mean_acc"]:
        a, b = fam[metric].values, nov[metric].values
        row[f"{metric}_fam_med"] = np.median(a)
        row[f"{metric}_nov_med"] = np.median(b)
        if len(a) >= 3 and len(b) >= 3:
            row[f"{metric}_p"] = mannwhitneyu(a, b, alternative="two-sided").pvalue
        else:
            row[f"{metric}_p"] = np.nan
    out_rows.append(row)

res = pd.DataFrame(out_rows)
pd.set_option("display.width", 200)
for target in ["identity", "change"]:
    print(f"\n===== {target} =====")
    print(res[res.target == target].round(4).to_string(index=False))
