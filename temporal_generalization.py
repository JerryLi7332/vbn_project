"""V1 all-units 时间泛化：训练窗 × 测试窗的 identity/change 解码矩阵。"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from spacetime_decoding import (
    N_SPLITS,
    RANDOM_STATE,
    _make_clf,
    build_count_tensor,
    get_region_units,
    load_filtered_trials,
    window_centers,
)
from vbn_extraction import OUTPUT_DIR, load_session_cache

N36 = [1044385384, 1044594870, 1051155866, 1055221968, 1055240613,
       1055403683, 1055415082, 1062755779, 1063010385, 1065449881,
       1065908084, 1067588044, 1067781390, 1071300149, 1081079981,
       1081090969, 1081429294, 1081431006, 1099598937, 1104052767,
       1104297538, 1108335514, 1108528422, 1109889304, 1116941914,
       1117148442, 1118324999, 1118512505, 1119946360, 1120251466,
       1128520325, 1128719842, 1130113579, 1130349290, 1139846596,
       1140102579]
SESSIONS = ([int(s) for s in os.environ["TG_SESSIONS"].split(",")]
            if os.environ.get("TG_SESSIONS") else N36)
REGION = "VISp"
ANCHORS_MS = [80, 110, 150]
OUT_DIR = OUTPUT_DIR / os.environ.get(
    "TG_OUTDIR", "temporal_generalization_VISp_allunits")


def generalization_matrix(X, y, scorer):
    n_windows = X.shape[0]
    matrix = np.full((n_windows, n_windows), np.nan)
    cv = StratifiedKFold(N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    for train_w in range(n_windows):
        scores = np.zeros((N_SPLITS, n_windows))
        for fold, (tr, te) in enumerate(cv.split(X[train_w], y)):
            clf = _make_clf()
            clf.fit(X[train_w][tr], y[tr])
            for test_w in range(n_windows):
                pred = clf.predict(X[test_w][te])
                scores[fold, test_w] = scorer(y[te], pred)
        matrix[train_w] = scores.mean(axis=0)
    return matrix


def run_session(session_id):
    cache = load_session_cache(session_id)
    spike_times = cache["spike_times"]
    trials = load_filtered_trials(cache)
    unit_ids = get_region_units(session_id, REGION, spike_times)
    if len(unit_ids) < 10:
        raise ValueError(f"VISp 神经元不足: {len(unit_ids)}")
    X = build_count_tensor(spike_times, unit_ids, trials["start_time"].values)
    _, centers = window_centers()
    result = {"times_ms": centers * 1000, "n_units": np.array(len(unit_ids))}

    labels = trials["image_name"].values
    result["identity"] = generalization_matrix(X, labels, accuracy_score)

    is_change = trials["is_change"].astype(bool).values
    is_repeat = trials["image_name"].values == trials["previous_image_name"].values
    mask = is_change | is_repeat
    if os.environ.get("TG_BALANCE_CHANGE", "0") == "1":
        rng = np.random.default_rng(RANDOM_STATE)
        change_idx = np.where(is_change)[0]
        repeat_idx = np.where(is_repeat)[0]
        n_per_class = min(len(change_idx), len(repeat_idx))
        mask = np.zeros(len(trials), dtype=bool)
        mask[change_idx] = True
        mask[rng.choice(repeat_idx, n_per_class, replace=False)] = True
    y = is_change[mask].astype(int)
    if min(np.bincount(y)) >= 20:
        result["change"] = generalization_matrix(
            X[:, mask, :], y, balanced_accuracy_score)
    return result


def load_or_run(session_id):
    path = OUT_DIR / f"{session_id}_temporal_generalization.npz"
    if path.exists():
        with np.load(path) as data:
            return {key: data[key] for key in data.files}
    result = run_session(session_id)
    np.savez_compressed(path, **result)
    print(f"已保存: {path}", flush=True)
    return result


def aggregate(results):
    times = next(iter(results.values()))["times_ms"]
    rows = []
    for target in ["identity", "change"]:
        matrices = [r[target] for r in results.values() if target in r]
        stack = np.stack(matrices)
        median = np.median(stack, axis=0)
        mean = np.mean(stack, axis=0)
        for i, train_ms in enumerate(times):
            for j, test_ms in enumerate(times):
                rows.append(dict(target=target, train_ms=train_ms,
                                 test_ms=test_ms, median=median[i, j],
                                 mean=mean[i, j], n_sessions=len(stack)))
        np.savez_compressed(OUT_DIR / f"cohort_{target}_matrices.npz",
                            times_ms=times, matrices=stack,
                            session_ids=np.array([sid for sid, r in results.items()
                                                  if target in r]),
                            median=median, mean=mean)
    pd.DataFrame(rows).to_csv(OUT_DIR / "cohort_temporal_generalization.csv",
                              index=False)


def plot_summary(results):
    times = next(iter(results.values()))["times_ms"]
    anchor_idx = [int(np.argmin(abs(times - t))) for t in ANCHORS_MS]
    for target, chance in [("identity", 0.125), ("change", 0.5)]:
        stack = np.stack([r[target] for r in results.values() if target in r])
        median = np.median(stack, axis=0)
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.8),
                                 gridspec_kw={"width_ratios": [1.25, 1, 1]})
        im = axes[0].imshow(median, origin="lower", aspect="auto",
                            extent=[times[0], times[-1], times[0], times[-1]],
                            vmin=chance, vmax=np.nanmax(median))
        axes[0].plot(times, times, color="white", ls="--", lw=0.8)
        axes[0].set(xlabel="test time (ms)", ylabel="train time (ms)",
                    title=f"{target}: cross-session median")
        fig.colorbar(im, ax=axes[0], label="decoding accuracy")
        for ax, reverse in [(axes[1], False), (axes[2], True)]:
            for idx in anchor_idx:
                values = median[:, idx] if reverse else median[idx, :]
                label = (f"test {times[idx]:.0f}ms" if reverse
                         else f"train {times[idx]:.0f}ms")
                ax.plot(times, values, lw=2, label=label)
            ax.axhline(chance, color="gray", ls="--", lw=1)
            ax.set(xlabel="train time (ms)" if reverse else "test time (ms)",
                   ylabel="median accuracy",
                   title="test at anchors" if reverse else "train at anchors")
            ax.legend()
        fig.suptitle(f"V1 all units, temporal generalization, n={len(stack)}")
        fig.tight_layout()
        out = OUT_DIR / f"cohort_{target}_temporal_generalization.png"
        fig.savefig(out, dpi=160)
        plt.close(fig)
        print(f"已保存: {out}", flush=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for i, session_id in enumerate(SESSIONS, 1):
        print(f"[{i}/{len(SESSIONS)}] session {session_id}", flush=True)
        try:
            results[session_id] = load_or_run(session_id)
        except Exception as exc:
            print(f"[{session_id}] 失败（跳过）: {exc}", flush=True)
    if not results:
        raise RuntimeError("没有可用 session")
    aggregate(results)
    plot_summary(results)
    print(f"完成：{len(results)} session，输出目录 {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
