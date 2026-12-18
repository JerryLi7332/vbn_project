"""
ruorong_replication.py —— 类别平衡训练集下重复 Ruorong 的 20-60→60-100ms 外推实验
====================================================================================

背景：
    Ruorong 的发现五："V1 对 change/no-change 的判断在 20-60ms 就已完成；
    60-100ms 携带前馈外推解释不了的额外图像身份信息"。其 change/no-change
    解码在全部 flash 上训练，no-change 约占 95%，plain accuracy 可靠
    "全猜 no-change"达到 ~0.94，因此该结论受类别不平衡污染。
    （见 learning_resouces/毕设-Ruorong周报合订本.pdf 汇报二）

本脚本（方案 1）：
    原样复用 analysis.py 的 TEST 1 框架（早窗 20-60ms / 晚窗 60-100ms、
    逐神经元岭回归外推 null、多类 logistic 5-fold 解码、排除 omission
    与 response_latency<100ms 的 flash、VISp 全部神经元），唯一改动是
    change 解码的训练集：change ∪ same-image repeat，并将 repeat 下采样
    到与 change 等数，使类别真实平衡（chance=0.5，plain accuracy 有意义）。
    identity 解码维持 Ruorong 原口径（全部 flash、8 类图像）作对照。
    permutation 检验只跑 change 组以控制耗时。

输出（OUTPUT_DIR/ruorong_replication/{早窗}_{晚窗}ms 子目录/）：
    ruorong_replication_{tag}.csv     每行 = session × target 的各窗口准确率
    ruorong_replication_{tag}.png     change/identity 三联准确率对比图
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from analysis import (build_session_features, fit_extrapolation_null,
                      decode_accuracy, residual_permutation_test,
                      MIN_TRIALS_PER_IMAGE)
from vbn_extraction import OUTPUT_DIR

# n=36 纯 wt/wt 主线队列（与 spacetime sbatch 三件套同一份名单；
# analysis.py 的 SESSIONS 是 97 全队列，不可用）。可用环境变量覆盖。
N36 = [1044385384, 1044594870, 1051155866, 1055221968, 1055240613,
       1055403683, 1055415082, 1062755779, 1063010385, 1065449881,
       1065908084, 1067588044, 1067781390, 1071300149, 1081079981,
       1081090969, 1081429294, 1081431006, 1099598937, 1104052767,
       1104297538, 1108335514, 1108528422, 1109889304, 1116941914,
       1117148442, 1118324999, 1118512505, 1119946360, 1120251466,
       1128520325, 1128719842, 1130113579, 1130349290, 1139846596,
       1140102579]
SESSIONS = ([int(s) for s in os.environ["RUORONG_SESSIONS"].split(",")]
            if os.environ.get("RUORONG_SESSIONS") else N36)

STRUCTURES = ["VISp"]           # 与 Ruorong 一致：V1 全部神经元，不抽样
N_PERM_CHANGE = 50              # permutation null 次数（与 TEST 1 相同）
MIN_TRIALS_PER_CLASS = 20       # 平衡后每类最少 trial 数，不足则跳过该 session

# 时间窗（秒）由环境变量配置，支持时间链外推：
# 默认 20-60→60-100ms（Ruorong 原口径）；
# RUORONG_EARLY_MS="60,100" RUORONG_LATE_MS="100,140" 等覆盖。
def _win(name, default):
    v = os.environ.get(name)
    return tuple(float(x) / 1000 for x in v.split(",")) if v else default

EARLY_WIN = _win("RUORONG_EARLY_MS", (0.020, 0.060))
LATE_WIN = _win("RUORONG_LATE_MS", (0.060, 0.100))
WIN_TAG = (f"{int(EARLY_WIN[0]*1000)}-{int(EARLY_WIN[1]*1000)}"
           f"_to_{int(LATE_WIN[0]*1000)}-{int(LATE_WIN[1]*1000)}")
OUT_DIR = OUTPUT_DIR / "ruorong_replication" / WIN_TAG


def _tag():
    from datetime import datetime
    return datetime.now().strftime("%Y%m%d_%H%M")


def extrapolation_table(early, late, labels):
    """Ruorong 三列：早期准确率 / 外推预测准确率 / 晚期准确率，附残差。"""
    predicted_late = fit_extrapolation_null(early, late)
    residual = late - predicted_late
    return dict(acc_early=decode_accuracy(early, labels),
                acc_late_null=decode_accuracy(predicted_late, labels),
                acc_late_actual=decode_accuracy(late, labels),
                acc_residual=decode_accuracy(residual, labels),
                _residual=residual)


def run_session(session_id, rng):
    feat = build_session_features(session_id, structures=STRUCTURES,
                                  verbose=False,
                                  early_window=EARLY_WIN,
                                  late_window=LATE_WIN)
    if feat is None:
        return []
    rows = []

    # (a) identity：全部 flash，与 Ruorong 原口径一致（图像类别天然均匀）
    labels = feat["image_id"]
    vals, counts = np.unique(labels, return_counts=True)
    keep = np.isin(labels, vals[counts >= MIN_TRIALS_PER_IMAGE])
    if keep.sum() >= 20 and len(np.unique(labels[keep])) >= 2:
        r = extrapolation_table(feat["early"][keep], feat["late"][keep],
                                labels[keep])
        r.pop("_residual")
        rows.append(dict(session_id=session_id, target="identity",
                         n_trials=int(keep.sum()),
                         n_class1=int(((~feat["is_change"]) & keep).sum()),
                         n_class2=int((feat["is_change"] & keep).sum()),
                         n_neurons=len(feat["unit_ids"]),
                         p_residual=np.nan, **r))

    # (b) change vs same-image repeat：repeat 下采样到与 change 等数
    idx_c = np.where(feat["is_change"])[0]
    idx_r = np.where(feat["is_repeat"])[0]
    n = min(len(idx_c), len(idx_r))
    if n >= MIN_TRIALS_PER_CLASS:
        idx = np.sort(np.concatenate(
            [idx_c, rng.choice(idx_r, n, replace=False)]))
        y = feat["is_change"][idx].astype(int)
        r = extrapolation_table(feat["early"][idx], feat["late"][idx], y)
        residual = r.pop("_residual")
        p_res = np.nan
        if not np.isnan(r["acc_residual"]):
            p_res, _ = residual_permutation_test(
                residual, y, r["acc_residual"], n_permutations=N_PERM_CHANGE)
        rows.append(dict(session_id=session_id, target="change",
                         n_trials=len(idx), n_class1=n, n_class2=n,
                         n_neurons=len(feat["unit_ids"]),
                         p_residual=p_res, **r))
    else:
        print(f"[{session_id}] change/repeat trial 不足 ({n})，跳过 change 解码",
              flush=True)
    return rows


def plot_results(df, tag):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    em = int(EARLY_WIN[0] * 1000), int(EARLY_WIN[1] * 1000)
    lm = int(LATE_WIN[0] * 1000), int(LATE_WIN[1] * 1000)
    cols = [("acc_early", f"early ({em[0]}-{em[1]}ms)"),
            ("acc_late_null", "late extrapolated (null)"),
            ("acc_late_actual", f"late ({lm[0]}-{lm[1]}ms)"),
            ("acc_residual", "residual")]
    for ax, (target, chance) in zip(axes, [("identity", 0.125), ("change", 0.5)]):
        sub = df[df["target"] == target].set_index("session_id").sort_index()
        x = np.arange(len(sub))
        w = 0.2
        for i, (col, lab) in enumerate(cols):
            ax.bar(x + i * w, sub[col], width=w, label=lab)
        ax.axhline(chance, color="gray", ls="--", lw=1)
        ax.set_xticks(x + 1.5 * w)
        ax.set_xticklabels(sub.index, rotation=90, fontsize=6)
        ax.set_title(f"{target} decoding (chance={chance})")
        ax.set_ylabel("accuracy")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Ruorong extrapolation replication, balanced change set, "
                 f"VISp all units, {WIN_TAG.replace('_to_', '→')}ms, "
                 f"n={df['session_id'].nunique()}", fontsize=12)
    fig.tight_layout()
    out = OUT_DIR / f"ruorong_replication_{tag}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"已保存: {out}", flush=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    for i, sid in enumerate(SESSIONS, 1):
        print(f"[{i}/{len(SESSIONS)}] session {sid}", flush=True)
        try:
            rows.extend(run_session(sid, rng))
        except Exception as e:
            print(f"[{sid}] 失败（跳过）: {e}", flush=True)
    df = pd.DataFrame(rows)
    tag = _tag()
    csv_path = OUT_DIR / f"ruorong_replication_{tag}.csv"
    df.to_csv(csv_path, index=False)
    print(f"已保存: {csv_path}", flush=True)

    for target in ["identity", "change"]:
        sub = df[df["target"] == target]
        if not len(sub):
            continue
        print(f"\n--- {target} (n={len(sub)}) ---", flush=True)
        for col in ["acc_early", "acc_late_null", "acc_late_actual",
                    "acc_residual"]:
            print(f"  {col:16s} 中位 {sub[col].median():.3f}", flush=True)
    ch = df[df["target"] == "change"]["acc_residual"].dropna()
    if len(ch) >= 3:
        chance = 0.5
        stat, p = stats.wilcoxon(ch - chance)
        print(f"\nchange 残差 vs chance=0.5: 中位 {ch.median():.3f}, "
              f"Wilcoxon p={p:.4f} (n={len(ch)})", flush=True)
    plot_results(df, tag)


if __name__ == "__main__":
    main()
