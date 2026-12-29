"""Beat-interval rhythm baseline v2 (wfdb.processing.xqrs_detect + |ECG| 50 ms snap)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import entropy as shannon_entropy
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import wfdb.processing as wp

SEED = 42
FS = 100
MIN_GAP_SAMPLES = int(0.3 * FS)  # 0.3 s = 30 samples at 100 Hz
SNAP_HALF_WIN = int(round(0.05 * FS))  # 50 ms = 5 samples at 100 Hz
IBI_BINS = np.arange(0.25, 2.05, 0.05)  # 50 ms bins across 30-240 bpm
FEATURE_NAMES = ["ibi_mean", "ibi_cv", "ibi_rmssd_norm", "ibi_pnn50", "ibi_entropy"]


def detect_ecg_peaks_v1(ecg_win: np.ndarray) -> np.ndarray:
    """v1 ECG peak detector (squared first derivative) kept only for beat-count comparison."""
    d2 = np.diff(ecg_win, prepend=ecg_win[0]) ** 2
    prom = float(np.percentile(d2, 90))
    peaks, _ = find_peaks(d2, distance=MIN_GAP_SAMPLES, prominence=max(prom, 1e-6))
    return peaks


def detect_ecg_peaks_v2(ecg_win: np.ndarray) -> np.ndarray:
    """Detect ECG R-peaks via xqrs_detect, then snap each peak to max(|ECG|) within +-50 ms."""
    raw_peaks = wp.xqrs_detect(sig=ecg_win.astype(np.float64), fs=FS, verbose=False)
    if len(raw_peaks) == 0:
        return np.array([], dtype=np.int64)

    snapped = []
    n = len(ecg_win)
    abs_ecg = np.abs(ecg_win)
    for p in raw_peaks:
        lo = max(0, int(p) - SNAP_HALF_WIN)
        hi = min(n, int(p) + SNAP_HALF_WIN + 1)
        snapped.append(lo + int(np.argmax(abs_ecg[lo:hi])))
    return np.unique(np.asarray(snapped, dtype=np.int64))


def detect_ppg_peaks(ppg_win: np.ndarray) -> np.ndarray:
    """Detect PPG systolic pulse peaks via prominence-based find_peaks (min gap 0.3 s)."""
    peaks, _ = find_peaks(ppg_win, distance=MIN_GAP_SAMPLES, prominence=0.3)
    return peaks


def extract_interval_features(peaks: np.ndarray, fs: float = float(FS)) -> np.ndarray:
    """Compute [mean, std/mean, RMSSD/mean, share(|dIBI| > 50 ms), entropy] from beat peaks."""
    if len(peaks) < 3:
        return np.full(5, np.nan, dtype=np.float64)

    ibi = np.diff(peaks).astype(np.float64) / fs
    mean_ibi = float(np.mean(ibi))
    if mean_ibi <= 0.0:
        return np.full(5, np.nan, dtype=np.float64)

    cv = float(np.std(ibi, ddof=1) / mean_ibi) if len(ibi) >= 2 else 0.0
    diffs = np.diff(ibi)
    rmssd_norm = float(np.sqrt(np.mean(diffs**2)) / mean_ibi)
    pnn50 = float(np.mean(np.abs(diffs) > 0.05))

    counts, _ = np.histogram(ibi, bins=IBI_BINS)
    ent = float(shannon_entropy(counts)) if counts.sum() > 0 else 0.0

    return np.array([mean_ibi, cv, rmssd_norm, pnn50, ent], dtype=np.float64)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(np.int64)
    return {
        "sensitivity": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "specificity": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
    }


def format_mean_std(metrics_list: list[dict[str, float]]) -> dict[str, str]:
    out = {}
    for k in ("sensitivity", "specificity", "f1", "auroc", "auprc"):
        vals = np.array([m[k] for m in metrics_list], dtype=np.float64)
        out[k] = f"{vals.mean():.4f} ± {vals.std(ddof=1):.4f}"
    return out


def make_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)),
        ]
    )


def plot_peaks_check_v2(
    ecg: np.ndarray,
    ppg: np.ndarray,
    labels: np.ndarray,
    subjects: np.ndarray,
    out_path: Path,
) -> None:
    """Plot detected v2 ECG and PPG peaks on the same 3 AF and 3 non-AF subjects."""
    af_subjs = sorted({s for s, y in zip(subjects, labels) if y == 1})[:3]
    non_af_subjs = sorted({s for s, y in zip(subjects, labels) if y == 0})[:3]
    chosen = [(s, "AF") for s in af_subjs] + [(s, "non-AF") for s in non_af_subjs]

    fig = plt.figure(figsize=(16, 9), constrained_layout=True)
    outer = gridspec.GridSpec(2, 3, figure=fig, hspace=0.28, wspace=0.18)
    t = np.arange(ecg.shape[1]) / float(FS)

    for idx, (sid, grp) in enumerate(chosen):
        win_idx = int(np.where(subjects == sid)[0][0])
        w_ecg = ecg[win_idx]
        w_ppg = ppg[win_idx]
        e_peaks = detect_ecg_peaks_v2(w_ecg)
        p_peaks = detect_ppg_peaks(w_ppg)

        row, col = divmod(idx, 3)
        inner = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[row, col], hspace=0.12)

        ax_e = fig.add_subplot(inner[0, 0])
        ax_p = fig.add_subplot(inner[1, 0], sharex=ax_e)

        ax_e.plot(t, w_ecg, color="#1f77b4", linewidth=0.7)
        ax_e.plot(t[e_peaks], w_ecg[e_peaks], "ro", markersize=3.5, label=f"{len(e_peaks)} peaks")
        ax_e.set_ylabel("ECG (z)")
        ax_e.set_title(
            f"{sid} ({grp}) | ECG={len(e_peaks)}, PPG={len(p_peaks)} peaks",
            fontsize=10,
            fontweight="bold",
        )
        ax_e.legend(loc="upper right", fontsize=8, framealpha=0.8)
        ax_e.grid(True, alpha=0.25)
        plt.setp(ax_e.get_xticklabels(), visible=False)

        ax_p.plot(t, w_ppg, color="#2ca02c", linewidth=0.8)
        ax_p.plot(t[p_peaks], w_ppg[p_peaks], "ro", markersize=3.5, label=f"{len(p_peaks)} peaks")
        ax_p.set_ylabel("PPG (z)")
        ax_p.set_xlabel("Time (s)")
        ax_p.set_xlim(0, 30)
        ax_p.legend(loc="upper right", fontsize=8, framealpha=0.8)
        ax_p.grid(True, alpha=0.25)

    fig.suptitle(
        "MIMIC PERform AF Peak Detection Check v2 (xqrs_detect + 50ms |ECG| snap)",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def append_results_md(results_md: Path, rows: list[dict[str, str]]) -> None:
    existing = results_md.read_text(encoding="utf-8")
    if "LogReg-Rhythm-v2" in existing:
        print("RESULTS.md already contains LogReg-Rhythm-v2 entries; skipping duplicate append.")
        return
    if not existing.endswith("\n"):
        existing += "\n"
    lines = [
        f"| {r['date']} | {r['model']} | {r['settings']} | "
        f"{r['sensitivity']} | {r['specificity']} | {r['f1']} | "
        f"{r['auroc']} | {r['auprc']} | {r['notes']} |"
        for r in rows
    ]
    results_md.write_text(existing + "\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data/processed/perform.npz"
    results_dir = project_root / "results"
    ckpt_dir = project_root / "checkpoints"
    app_models_dir = project_root / "app/models"
    results_md = project_root / "RESULTS.md"

    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    app_models_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(data_path, allow_pickle=False)
    ecg = data["ecg"].astype(np.float64)
    ppg = data["ppg"].astype(np.float64)
    labels = data["label"].astype(np.int64)
    subjects = data["subject_id"].astype(str)

    n_wins = len(labels)
    X_ecg = np.zeros((n_wins, 5), dtype=np.float64)
    X_ppg = np.zeros((n_wins, 5), dtype=np.float64)
    ecg_v1_counts = np.zeros(n_wins, dtype=np.int64)
    ecg_v2_counts = np.zeros(n_wins, dtype=np.int64)
    ppg_counts = np.zeros(n_wins, dtype=np.int64)

    for i in range(n_wins):
        ep_v1 = detect_ecg_peaks_v1(ecg[i])
        ep_v2 = detect_ecg_peaks_v2(ecg[i])
        pp = detect_ppg_peaks(ppg[i])
        ecg_v1_counts[i] = len(ep_v1)
        ecg_v2_counts[i] = len(ep_v2)
        ppg_counts[i] = len(pp)
        X_ecg[i] = extract_interval_features(ep_v2)
        X_ppg[i] = extract_interval_features(pp)

    X_fusion = np.hstack([X_ecg, X_ppg])
    print(
        f"Extracted v2 rhythm features for {n_wins} windows | "
        f"ECG v2 peaks range=[{ecg_v2_counts.min()}, {ecg_v2_counts.max()}] "
        f"(NaN rows={int(np.isnan(X_ecg).any(axis=1).sum())}) | "
        f"PPG peaks range=[{ppg_counts.min()}, {ppg_counts.max()}] "
        f"(NaN rows={int(np.isnan(X_ppg).any(axis=1).sum())})"
    )

    # Compare non-AF beat counts per window: v1 vs v2 against PPG
    non_af_mask = labels == 0
    diff_v1 = np.abs(ecg_v1_counts[non_af_mask] - ppg_counts[non_af_mask])
    diff_v2 = np.abs(ecg_v2_counts[non_af_mask] - ppg_counts[non_af_mask])
    print("\n=== Non-AF Beat Count Comparison per 30 s Window (639 windows, 16 subjects) ===")
    print(
        f"  v1 | ECG mean={ecg_v1_counts[non_af_mask].mean():.2f}, "
        f"PPG mean={ppg_counts[non_af_mask].mean():.2f}, "
        f"mean |ECG-PPG|={diff_v1.mean():.2f} (max={diff_v1.max()}, exact matches={(diff_v1 == 0).sum()}/639)"
    )
    print(
        f"  v2 | ECG mean={ecg_v2_counts[non_af_mask].mean():.2f}, "
        f"PPG mean={ppg_counts[non_af_mask].mean():.2f}, "
        f"mean |ECG-PPG|={diff_v2.mean():.2f} (max={diff_v2.max()}, exact matches={(diff_v2 == 0).sum()}/639)"
    )
    print("  Per-subject non-AF means (v1_ECG vs v2_ECG vs PPG):")
    for sid in sorted(set(subjects[non_af_mask].tolist())):
        m = subjects == sid
        print(
            f"    {sid}: v1_ECG={ecg_v1_counts[m].mean():.2f}, "
            f"v2_ECG={ecg_v2_counts[m].mean():.2f}, "
            f"PPG={ppg_counts[m].mean():.2f}, "
            f"|v1-PPG|={np.abs(ecg_v1_counts[m] - ppg_counts[m]).mean():.2f}, "
            f"|v2-PPG|={np.abs(ecg_v2_counts[m] - ppg_counts[m]).mean():.2f}"
        )

    # Same 5-fold subject-grouped splits and seed as src/train.py
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(outer_cv.split(ecg, labels, groups=subjects))

    modes = {"ecg": X_ecg, "ppg": X_ppg, "fusion": X_fusion}
    today = date.today().isoformat()
    md_rows: list[dict[str, str]] = []
    win_summaries: dict[str, dict[str, str]] = {}
    subj_fold_summaries: dict[str, dict[str, str]] = {}
    subj_oof_summaries: dict[str, dict[str, float]] = {}

    for mode_name, X in modes.items():
        print(f"\n=== Logistic Regression v2 ({mode_name}) ===")
        win_fold_metrics: list[dict[str, float]] = []
        subj_fold_metrics: list[dict[str, float]] = []
        oof_subj_probs: dict[str, list[float]] = {}
        oof_subj_true: dict[str, int] = {}

        for fold_idx, (tr_idx, te_idx) in enumerate(splits, start=1):
            assert set(subjects[tr_idx]).isdisjoint(set(subjects[te_idx]))

            pipe = make_pipeline()
            pipe.fit(X[tr_idx], labels[tr_idx])
            te_prob = pipe.predict_proba(X[te_idx])[:, 1]
            te_y = labels[te_idx]

            w_m = compute_metrics(te_y, te_prob)
            win_fold_metrics.append(w_m)

            fold_subjs = sorted(set(subjects[te_idx].tolist()))
            s_y = np.array([int(te_y[subjects[te_idx] == s][0]) for s in fold_subjs])
            s_p = np.array([float(np.mean(te_prob[subjects[te_idx] == s])) for s in fold_subjs])
            s_m = compute_metrics(s_y, s_p)
            subj_fold_metrics.append(s_m)

            for s, yv, pv in zip(fold_subjs, s_y, s_p):
                oof_subj_true[s] = int(yv)
                oof_subj_probs.setdefault(s, []).append(float(pv))

            print(
                f"  Fold {fold_idx} Win : Sens={w_m['sensitivity']:.4f}, Spec={w_m['specificity']:.4f}, "
                f"F1={w_m['f1']:.4f}, AUROC={w_m['auroc']:.4f}, AUPRC={w_m['auprc']:.4f}"
            )
            print(
                f"  Fold {fold_idx} Subj: Sens={s_m['sensitivity']:.4f}, Spec={s_m['specificity']:.4f}, "
                f"F1={s_m['f1']:.4f}, AUROC={s_m['auroc']:.4f}, AUPRC={s_m['auprc']:.4f}"
            )

        win_summaries[mode_name] = format_mean_std(win_fold_metrics)
        subj_fold_summaries[mode_name] = format_mean_std(subj_fold_metrics)

        all_s = sorted(oof_subj_true)
        oof_m = compute_metrics(
            np.array([oof_subj_true[s] for s in all_s]),
            np.array([float(np.mean(oof_subj_probs[s])) for s in all_s]),
        )
        subj_oof_summaries[mode_name] = oof_m

        md_rows.append(
            {
                "date": today,
                "model": f"LogReg-Rhythm-v2 ({mode_name})",
                "settings": "v2: xqrs_detect+50ms |ECG| snap; 5-fold StratifiedGroupKFold, StandardScaler+LogReg(balanced), seed=42",
                "sensitivity": win_summaries[mode_name]["sensitivity"],
                "specificity": win_summaries[mode_name]["specificity"],
                "f1": win_summaries[mode_name]["f1"],
                "auroc": win_summaries[mode_name]["auroc"],
                "auprc": win_summaries[mode_name]["auprc"],
                "notes": (
                    f"Subj fold AUROC={subj_fold_summaries[mode_name]['auroc']}; "
                    f"OOF Subj Sens={oof_m['sensitivity']:.4f}, Spec={oof_m['specificity']:.4f}, "
                    f"F1={oof_m['f1']:.4f}, AUROC={oof_m['auroc']:.4f}, AUPRC={oof_m['auprc']:.4f}"
                ),
            }
        )

    print("\n=== v2 Window-Level 5-Fold CV Results (Mean ± Std) ===")
    header = f"{'Mode':<8} | {'Sensitivity':<16} | {'Specificity':<16} | {'F1':<16} | {'AUROC':<16} | {'AUPRC':<16}"
    print(header)
    print("-" * len(header))
    for mode_name in modes:
        r = win_summaries[mode_name]
        print(
            f"{mode_name:<8} | {r['sensitivity']:<16} | {r['specificity']:<16} | "
            f"{r['f1']:<16} | {r['auroc']:<16} | {r['auprc']:<16}"
        )

    print("\n=== v2 Subject-Level 5-Fold CV Results (Mean ± Std across folds) ===")
    print(header)
    print("-" * len(header))
    for mode_name in modes:
        r = subj_fold_summaries[mode_name]
        print(
            f"{mode_name:<8} | {r['sensitivity']:<16} | {r['specificity']:<16} | "
            f"{r['f1']:<16} | {r['auroc']:<16} | {r['auprc']:<16}"
        )

    print("\n=== v2 Subject-Level Pooled OOF Results (35 subjects) ===")
    print(header)
    print("-" * len(header))
    for mode_name in modes:
        m = subj_oof_summaries[mode_name]
        print(
            f"{mode_name:<8} | {m['sensitivity']:<16.4f} | {m['specificity']:<16.4f} | "
            f"{m['f1']:<16.4f} | {m['auroc']:<16.4f} | {m['auprc']:<16.4f}"
        )

    # Fit final models on all 35 subjects and save to checkpoints/ and app/models/
    print("\n=== Saving Final Models Fitted on All 35 Subjects (1399 Windows) ===")
    for mode_name, X in modes.items():
        final_pipe = make_pipeline()
        final_pipe.fit(X, labels)
        feat_names = (
            [f"ecg_{f}" for f in FEATURE_NAMES]
            if mode_name == "ecg"
            else ([f"ppg_{f}" for f in FEATURE_NAMES] if mode_name == "ppg" else [f"ecg_{f}" for f in FEATURE_NAMES] + [f"ppg_{f}" for f in FEATURE_NAMES])
        )
        bundle = {
            "model": final_pipe,
            "mode": mode_name,
            "version": "v2",
            "fs": FS,
            "feature_names": feat_names,
            "n_subjects": len(set(subjects.tolist())),
            "n_windows": n_wins,
        }
        ckpt_path = ckpt_dir / f"rhythm_{mode_name}.joblib"
        app_path = app_models_dir / f"rhythm_{mode_name}.joblib"
        joblib.dump(bundle, ckpt_path)
        joblib.dump(bundle, app_path)
        print(f"  Saved {ckpt_path} and {app_path}")

    plot_path = results_dir / "peaks_check_v2.png"
    plot_peaks_check_v2(ecg, ppg, labels, subjects, plot_path)
    print(f"\nSaved v2 peaks plot to {plot_path}")

    append_results_md(results_md, md_rows)
    print(f"Appended {len(md_rows)} rows to {results_md}")


if __name__ == "__main__":
    main()
