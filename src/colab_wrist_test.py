"""Evaluate frozen MIMIC PERform AF rhythm_v2 models on Zenodo 23921320 wrist subset in Colab.

Usage in Colab (after running src/colab_wrist_subset.py):
    python src/colab_wrist_test.py
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import io
from pathlib import Path
import sys
from typing import Any

import h5py
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocess_perform import (  # noqa: E402
    MAX_NAN_FRAC,
    TARGET_FS,
    TARGET_LEN,
    WINDOW_SEC,
    interpolate_nans,
    is_flat,
    zscore,
)
from rhythm_v2 import (  # noqa: E402
    detect_ecg_peaks_v2,
    detect_ppg_peaks,
    extract_interval_features,
)

DEFAULT_RAW_DIR = Path("/content/wrist_raw")
DEFAULT_SUBJECTS = ("006", "028", "031")
MODELS_DIR = PROJECT_ROOT / "app/models"
MIN_PEAKS_PER_WINDOW = 15  # Same low-quality rule as app/app.py
AF_HIGH_THRESH = 0.90
NON_AF_LOW_THRESH = 0.10


class TeeLogger:
    """Print to stdout while capturing output for results/wrist_test_summary.txt."""

    def __init__(self) -> None:
        self._buf = io.StringIO()

    def log(self, msg: str = "") -> None:
        print(msg, flush=True)
        self._buf.write(msg + "\n")

    def text(self) -> str:
        return self._buf.getvalue()


def decode_h5_value(h5file: h5py.File, obj: Any) -> Any:
    """Decode scalar, string, or HDF5 reference values from MATLAB v7.3 files."""
    if isinstance(obj, h5py.Reference):
        return decode_h5_value(h5file, h5file[obj])
    if isinstance(obj, h5py.Dataset):
        arr = obj[:]
        if arr.dtype == object:
            flat = [decode_h5_value(h5file, ref) for ref in arr.flatten()]
            return flat[0] if len(flat) == 1 else flat
        if arr.dtype == np.uint16:
            return "".join(chr(int(c)) for c in arr.flatten() if int(c) != 0)
        if arr.dtype.kind in ("S", "U"):
            if arr.size == 1:
                val = arr.flatten()[0]
                return val.decode("utf-8", errors="replace") if isinstance(val, bytes) else str(val)
            return [
                v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)
                for v in arr.flatten()
            ]
        if arr.size == 1:
            return arr.flatten()[0].item()
        return arr
    return obj


def parse_clock_seconds(day_val: Any, time_val: Any) -> float:
    """Convert (recording_startday, recording_starttime) to seconds since day 0."""
    day = int(float(str(day_val).strip()))
    parts = str(time_val).strip().split(":")
    h, m, s = float(parts[0]), float(parts[1]), float(parts[2])
    return day * 86400.0 + h * 3600.0 + m * 60.0 + s


def compute_offset_seconds(
    ecg_day: Any, ecg_time: Any, seg_day: Any, seg_time: Any
) -> float:
    """Offset in seconds = (day difference * 86400) + time difference."""
    return parse_clock_seconds(seg_day, seg_time) - parse_clock_seconds(ecg_day, ecg_time)


def read_header_rates(h5file: h5py.File) -> dict[str, float]:
    """Read channel names and sampling rates from signalHeader."""
    if "signalHeader/signal_labels" not in h5file or "signalHeader/samples_in_record" not in h5file:
        return {}
    labels = [str(decode_h5_value(h5file, r)) for r in h5file["signalHeader/signal_labels"][:].flatten()]
    rates = [
        float(np.asarray(decode_h5_value(h5file, r)).flat[0])
        for r in h5file["signalHeader/samples_in_record"][:].flatten()
    ]
    return dict(zip(labels, rates))


def find_dataset(h5file: h5py.File, preferred: tuple[str, ...], exclude: tuple[str, ...] = ()) -> h5py.Dataset:
    """Locate a dataset in h5file by exact name first, then case-insensitive substring."""
    datasets: dict[str, h5py.Dataset] = {}

    def _visit(name: str, obj: Any) -> None:
        if name.startswith("#refs#") or "signalheader" in name.lower():
            return
        if isinstance(obj, h5py.Dataset):
            datasets[name] = obj

    h5file.visititems(_visit)

    for name in preferred:
        if name in datasets:
            ds = datasets[name]
            return h5file[ds[:].flatten()[0]] if (ds.dtype == object and ds.size == 1) else ds

    low_map = {k.lower(): k for k in datasets}
    for name in preferred:
        if name.lower() in low_map:
            ds = datasets[low_map[name.lower()]]
            return h5file[ds[:].flatten()[0]] if (ds.dtype == object and ds.size == 1) else ds

    matches = []
    for k, ds in datasets.items():
        kl = k.lower()
        if any(ex in kl for ex in exclude):
            continue
        if any(p.lower() in kl for p in preferred):
            matches.append((ds.size, k, ds))
    if not matches:
        raise KeyError(f"Could not find dataset matching {preferred} in {list(datasets.keys())}")
    matches.sort(reverse=True)
    ds = matches[0][2]
    return h5file[ds[:].flatten()[0]] if (ds.dtype == object and ds.size == 1) else ds


def extract_slice(ds: h5py.Dataset, start: int, stop: int) -> np.ndarray:
    """Read [start:stop] slice from an HDF5 dataset without loading the full array."""
    if ds.ndim == 1:
        return np.asarray(ds[start:stop], dtype=np.float64)
    axis = int(np.argmax(ds.shape))
    sl = [slice(None), slice(None)]
    sl[axis] = slice(start, stop)
    return np.asarray(ds[tuple(sl)], dtype=np.float64).reshape(-1)


def load_ecg_annotations(
    ecg_h5: h5py.File, ecg_fs: float, ecg_len: int, logger: TeeLogger
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load QRSindex, rr, and AF_annotation, verify 0- vs 1-based indexing, return interval bounds/labels."""
    qrs_ds = find_dataset(ecg_h5, ("QRSindex", "QRS_indices", "qrs"))
    rr_ds = find_dataset(ecg_h5, ("rr", "RR_intervals", "rri"))
    af_ds = find_dataset(ecg_h5, ("AF_annotation", "af_annotation", "af"))

    qrs = np.asarray(qrs_ds[:], dtype=np.float64).reshape(-1)
    rr = np.asarray(rr_ds[:], dtype=np.float64).reshape(-1)
    af_ann = np.asarray(af_ds[:], dtype=np.float64).reshape(-1)

    valid_qrs = qrs[~np.isnan(qrs)]
    qmin = float(np.min(valid_qrs)) if valid_qrs.size else 0.0
    qmax = float(np.max(valid_qrs)) if valid_qrs.size else 0.0

    # Check sample indices vs seconds and 0- vs 1-based indexing
    ecg_dur_s = ecg_len / ecg_fs
    if qmax <= ecg_dur_s * 1.05 and qmax < ecg_len * 0.1:
        indexing_desc = f"seconds (min={qmin:.3f}s, max={qmax:.3f}s)"
        qrs_sec = qrs
    else:
        # Compare diff(QRSindex)/fs against rr to inspect alignment and check 0- vs 1-based
        is_one_based = qmin >= 1.0
        indexing_desc = (
            f"{'1-based' if is_one_based else '0-based'} sample indices at {ecg_fs:g} Hz "
            f"(min={qmin:.0f}, max={qmax:.0f}, ecg_len={ecg_len})"
        )
        qrs_sec = (qrs - (1.0 if is_one_based else 0.0)) / ecg_fs

    n_intervals = min(len(qrs_sec) - 1, len(rr), len(af_ann))
    int_starts = qrs_sec[:n_intervals]
    int_ends = qrs_sec[1 : n_intervals + 1]
    int_af = af_ann[:n_intervals]

    # Sanity check rr[i] against QRSindex[i+1] - QRSindex[i]
    rr_s = rr[:n_intervals]
    if np.nanmedian(rr_s) > 20.0:
        rr_s = rr_s / 1000.0
    valid_diff = ~np.isnan(int_starts) & ~np.isnan(int_ends) & ~np.isnan(rr_s)
    med_rr_diff = (
        float(np.median(np.abs((int_ends[valid_diff] - int_starts[valid_diff]) - rr_s[valid_diff])))
        if np.any(valid_diff)
        else float("nan")
    )

    valid_bounds = ~np.isnan(int_starts) & ~np.isnan(int_ends)
    int_starts = int_starts[valid_bounds]
    int_ends = int_ends[valid_bounds]
    int_af = int_af[valid_bounds]

    uniq_af = np.unique(int_af[~np.isnan(int_af)]).tolist()
    logger.log(
        f"  QRSindex: len={len(qrs)} ({indexing_desc}) | rr len={len(rr)} | "
        f"AF_annotation len={len(af_ann)} unique={uniq_af[:10]} | "
        f"median |dQRS - rr| = {med_rr_diff:.5f} s"
    )
    return int_starts, int_ends, int_af


def label_window_from_intervals(
    int_starts: np.ndarray,
    int_ends: np.ndarray,
    int_af: np.ndarray,
    win_start_s: float,
    win_end_s: float,
) -> tuple[int | None, float, int]:
    """Return (label, af_fraction, n_intervals) or (None, af_frac, n_int) if ambiguous/empty."""
    i0 = max(0, int(np.searchsorted(int_ends, win_start_s, side="right")))
    i1 = min(len(int_starts), int(np.searchsorted(int_starts, win_end_s, side="left")))
    if i1 <= i0:
        return None, float("nan"), 0

    seg_af = int_af[i0:i1]
    valid = ~np.isnan(seg_af)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return None, float("nan"), 0

    af_frac = float(np.mean(seg_af[valid] > 0))
    if af_frac >= AF_HIGH_THRESH:
        return 1, af_frac, n_valid
    if af_frac <= NON_AF_LOW_THRESH:
        return 0, af_frac, n_valid
    return None, af_frac, n_valid


def preprocess_window(
    w_ecg: np.ndarray,
    w_ppg: np.ndarray,
    ecg_fs: float,
    ppg_fs: float,
    ecg_sos: np.ndarray,
    ppg_sos: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    """Preprocess one 30s ECG+PPG slice using exact preprocess_perform logic."""
    if np.isnan(w_ecg).mean() > MAX_NAN_FRAC or np.isnan(w_ppg).mean() > MAX_NAN_FRAC:
        return None, None, "dropped_nan"
    if is_flat(w_ecg) or is_flat(w_ppg):
        return None, None, "dropped_flat"

    w_ecg_i = interpolate_nans(w_ecg)
    w_ppg_i = interpolate_nans(w_ppg)

    ecg_ratio = Fraction(TARGET_FS, int(round(ecg_fs)))
    ppg_ratio = Fraction(TARGET_FS, int(round(ppg_fs)))
    w_ecg_rs = resample_poly(w_ecg_i, ecg_ratio.numerator, ecg_ratio.denominator)
    w_ppg_rs = resample_poly(w_ppg_i, ppg_ratio.numerator, ppg_ratio.denominator)

    if len(w_ecg_rs) != TARGET_LEN or len(w_ppg_rs) != TARGET_LEN:
        return None, None, "dropped_len"

    w_ecg_f = sosfiltfilt(ecg_sos, w_ecg_rs)
    w_ppg_f = sosfiltfilt(ppg_sos, w_ppg_rs)

    if is_flat(w_ecg_f) or is_flat(w_ppg_f):
        return None, None, "dropped_flat"

    return zscore(w_ecg_f), zscore(w_ppg_f), None


def save_wrist_peaks_plot(kept_windows: list[dict[str, Any]], out_path: Path) -> None:
    """Save results/wrist_peaks.png showing up to 3 AF and 3 non-AF windows with detected peaks."""
    af_wins = [w for w in kept_windows if w["label"] == 1]
    non_af_wins = [w for w in kept_windows if w["label"] == 0]

    # Pick diverse subjects first when available
    def pick_diverse(pool: list[dict[str, Any]], k: int = 3) -> list[dict[str, Any]]:
        chosen: list[dict[str, Any]] = []
        seen_subjs: set[str] = set()
        for w in pool:
            if w["subject_id"] not in seen_subjs:
                chosen.append(w)
                seen_subjs.add(w["subject_id"])
                if len(chosen) == k:
                    return chosen
        for w in pool:
            if w not in chosen:
                chosen.append(w)
                if len(chosen) == k:
                    return chosen
        return chosen

    selected = pick_diverse(af_wins, 3) + pick_diverse(non_af_wins, 3)
    if not selected:
        raise RuntimeError("No valid AF or non-AF windows available to plot wrist_peaks.png.")

    n_cols = 3
    n_rows = 2 if len(selected) > 3 else 1
    fig = plt.figure(figsize=(16, 4.5 * n_rows), constrained_layout=True)
    outer = gridspec.GridSpec(n_rows, n_cols, figure=fig, hspace=0.28, wspace=0.18)
    t = np.arange(TARGET_LEN) / float(TARGET_FS)

    for idx, w in enumerate(selected):
        row, col = divmod(idx, n_cols)
        inner = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[row, col], hspace=0.12)
        ax_e = fig.add_subplot(inner[0, 0])
        ax_p = fig.add_subplot(inner[1, 0], sharex=ax_e)

        e_sig = w["ecg_proc"]
        p_sig = w["ppg_proc"]
        ep = w["ecg_peaks"]
        pp = w["ppg_peaks"]
        lbl_str = "AF" if w["label"] == 1 else "non-AF"

        ax_e.plot(t, e_sig, color="#1f77b4", linewidth=0.7)
        ax_e.plot(t[ep], e_sig[ep], "ro", markersize=3.5, label=f"{len(ep)} peaks")
        ax_e.set_ylabel("ECG (z)")
        ax_e.set_title(
            f"Subj {w['subject_id']} ({lbl_str}) | seg {w['seg_idx']} ({w['sync_method']}) "
            f"| t={w['t_ecg_start_s']:.0f}s",
            fontsize=9.5,
            fontweight="bold",
        )
        ax_e.legend(loc="upper right", fontsize=8, framealpha=0.8)
        ax_e.grid(True, alpha=0.25)
        plt.setp(ax_e.get_xticklabels(), visible=False)

        ax_p.plot(t, p_sig, color="#2ca02c", linewidth=0.8)
        ax_p.plot(t[pp], p_sig[pp], "ro", markersize=3.5, label=f"{len(pp)} peaks")
        ax_p.set_ylabel("PPG (z)")
        ax_p.set_xlabel("Time (s)")
        ax_p.set_xlim(0, WINDOW_SEC)
        ax_p.legend(loc="upper right", fontsize=8, framealpha=0.8)
        ax_p.grid(True, alpha=0.25)

    fig.suptitle(
        "Wrist Dataset Peak Detection Check (3 AF vs 3 non-AF 30 s Windows)",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def format_eval_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> str:
    """Format metrics, reporting only Specificity and FAR when no AF windows exist."""
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    y_pred = (y_prob >= 0.5).astype(np.int64)

    if n_pos == 0 and n_neg > 0:
        spec = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))
        far = 1.0 - spec
        return f"Spec={spec:.4f}, FAR={far:.4f} (no AF windows)"
    if n_neg == 0 and n_pos > 0:
        sens = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
        return f"Sens={sens:.4f} (no non-AF windows)"
    if n_pos == 0 and n_neg == 0:
        return "No valid windows"

    sens = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    spec = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    auroc = float(roc_auc_score(y_true, y_prob))
    auprc = float(average_precision_score(y_true, y_prob))
    return f"Sens={sens:.4f}, Spec={spec:.4f}, F1={f1:.4f}, AUROC={auroc:.4f}, AUPRC={auprc:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen rhythm_v2 models on Zenodo 23921320 wrist subset.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--subjects", nargs="+", default=list(DEFAULT_SUBJECTS))
    args = parser.parse_args()

    logger = TeeLogger()
    results_dir = args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen app/models/rhythm_{ecg,ppg,fusion}.joblib
    models = {
        mode: joblib.load(MODELS_DIR / f"rhythm_{mode}.joblib")
        for mode in ("ecg", "ppg", "fusion")
    }
    logger.log(f"Loaded frozen models from {MODELS_DIR}")

    ecg_sos = butter(4, [0.5, 40.0], btype="bandpass", fs=float(TARGET_FS), output="sos")
    ppg_sos = butter(4, [0.5, 8.0], btype="bandpass", fs=float(TARGET_FS), output="sos")

    kept_windows: list[dict[str, Any]] = []
    subject_reject_stats: dict[str, dict[str, int]] = {}

    for sid in args.subjects:
        ecg_path = args.raw_dir / f"{sid}_ECG.mat"
        ppg_path = args.raw_dir / f"{sid}_PPG.mat"
        if not ecg_path.exists() or not ppg_path.exists():
            raise FileNotFoundError(f"Missing files for subject {sid}: {ecg_path}, {ppg_path}")

        logger.log(f"\n=== Subject {sid} ===")
        stats = {
            "total_ppg_windows": 0,
            "skipped_outside_ecg": 0,
            "dropped_mixed_or_unlabeled": 0,
            "dropped_nan": 0,
            "dropped_flat": 0,
            "dropped_len": 0,
            "dropped_low_peaks": 0,
            "kept": 0,
        }

        with h5py.File(ecg_path, "r") as ecg_h5, h5py.File(ppg_path, "r") as ppg_h5:
            ecg_rates = read_header_rates(ecg_h5)
            ppg_rates = read_header_rates(ppg_h5)
            ecg_fs = next((v for k, v in ecg_rates.items() if "ecg" in k.lower()), 500.0)
            ppg_fs = ppg_rates.get("PPG_GREEN", 100.0)

            ecg_ds = find_dataset(ecg_h5, ("ECG", "ecg"), exclude=("acc", "time", "day"))
            ecg_len = int(ecg_ds.size)
            ecg_day = decode_h5_value(ecg_h5, ecg_h5["recording_startday"])
            ecg_time = decode_h5_value(ecg_h5, ecg_h5["recording_starttime"])
            logger.log(f"  ECG: fs={ecg_fs:g} Hz, len={ecg_len} ({ecg_len / ecg_fs / 3600:.2f} h), start=day {ecg_day} {ecg_time}")
            logger.log(f"  PPG: fs={ppg_fs:g} Hz, segments={ppg_h5['PPG_GREEN'].shape[0]}")

            int_starts, int_ends, int_af = load_ecg_annotations(ecg_h5, ecg_fs, ecg_len, logger)

            ppg_win_len = int(round(WINDOW_SEC * ppg_fs))
            ecg_win_len = int(round(WINDOW_SEC * ecg_fs))
            n_segs = ppg_h5["PPG_GREEN"].shape[0]

            for seg_idx in range(n_segs):
                seg_day = decode_h5_value(ppg_h5, ppg_h5["recording_startday"][seg_idx, 0])
                seg_time = decode_h5_value(ppg_h5, ppg_h5["recording_starttime"][seg_idx, 0])
                sync_method = str(decode_h5_value(ppg_h5, ppg_h5["sync_method"][seg_idx, 0]))
                offset_s = compute_offset_seconds(ecg_day, ecg_time, seg_day, seg_time)

                ppg_ds = ppg_h5[ppg_h5["PPG_GREEN"][seg_idx, 0]]
                n_seg_wins = int(ppg_ds.size) // ppg_win_len

                for w_idx in range(n_seg_wins):
                    stats["total_ppg_windows"] += 1
                    win_start_s = offset_s + w_idx * float(WINDOW_SEC)
                    win_end_s = win_start_s + float(WINDOW_SEC)

                    e0 = int(round(win_start_s * ecg_fs))
                    e1 = e0 + ecg_win_len
                    if e0 < 0 or e1 > ecg_len:
                        stats["skipped_outside_ecg"] += 1
                        continue

                    label, af_frac, n_int = label_window_from_intervals(
                        int_starts, int_ends, int_af, win_start_s, win_end_s
                    )
                    if label is None:
                        stats["dropped_mixed_or_unlabeled"] += 1
                        continue

                    p0 = w_idx * ppg_win_len
                    p1 = p0 + ppg_win_len
                    w_ppg = extract_slice(ppg_ds, p0, p1)
                    w_ecg = extract_slice(ecg_ds, e0, e1)

                    w_ecg_z, w_ppg_z, drop_reason = preprocess_window(
                        w_ecg, w_ppg, ecg_fs, ppg_fs, ecg_sos, ppg_sos
                    )
                    if drop_reason is not None or w_ecg_z is None or w_ppg_z is None:
                        stats[drop_reason or "dropped_flat"] += 1
                        continue

                    e_peaks = detect_ecg_peaks_v2(w_ecg_z.astype(np.float64))
                    p_peaks = detect_ppg_peaks(w_ppg_z.astype(np.float64))
                    e_feats = extract_interval_features(e_peaks)
                    p_feats = extract_interval_features(p_peaks)

                    ecg_ok = len(e_peaks) >= MIN_PEAKS_PER_WINDOW and not np.isnan(e_feats).any()
                    ppg_ok = len(p_peaks) >= MIN_PEAKS_PER_WINDOW and not np.isnan(p_feats).any()
                    if not (ecg_ok and ppg_ok):
                        stats["dropped_low_peaks"] += 1
                        continue

                    stats["kept"] += 1
                    kept_windows.append(
                        {
                            "subject_id": sid,
                            "seg_idx": seg_idx + 1,
                            "sync_method": sync_method,
                            "startday": str(seg_day),
                            "starttime": str(seg_time),
                            "t_ecg_start_s": win_start_s,
                            "t_ecg_end_s": win_end_s,
                            "label": int(label),
                            "af_interval_frac": af_frac,
                            "n_intervals": n_int,
                            "ecg_peaks_n": int(len(e_peaks)),
                            "ppg_peaks_n": int(len(p_peaks)),
                            "ecg_feats": e_feats,
                            "ppg_feats": p_feats,
                            "ecg_proc": w_ecg_z,
                            "ppg_proc": w_ppg_z,
                            "ecg_peaks": e_peaks,
                            "ppg_peaks": p_peaks,
                        }
                    )

        subject_reject_stats[sid] = stats
        rejected = stats["total_ppg_windows"] - stats["kept"]
        logger.log(
            f"  Windows: total={stats['total_ppg_windows']}, kept={stats['kept']}, rejected={rejected} "
            f"(outside_ecg={stats['skipped_outside_ecg']}, mixed/unlabeled={stats['dropped_mixed_or_unlabeled']}, "
            f"nan={stats['dropped_nan']}, flat={stats['dropped_flat']}, low_peaks={stats['dropped_low_peaks']})"
        )

    if not kept_windows:
        raise RuntimeError("No valid windows remained across the selected subjects.")

    # Step 5: Save results/wrist_peaks.png BEFORE scoring
    peaks_plot_path = results_dir / "wrist_peaks.png"
    save_wrist_peaks_plot(kept_windows, peaks_plot_path)
    logger.log(f"\nSaved {peaks_plot_path} before scoring.")

    # Step 6: Score ecg, ppg, and fusion on the exact same kept windows
    X_ecg = np.vstack([w["ecg_feats"] for w in kept_windows])
    X_ppg = np.vstack([w["ppg_feats"] for w in kept_windows])
    X_fusion = np.hstack([X_ecg, X_ppg])

    ecg_probs = models["ecg"]["model"].predict_proba(X_ecg)[:, 1]
    ppg_probs = models["ppg"]["model"].predict_proba(X_ppg)[:, 1]
    fusion_probs = models["fusion"]["model"].predict_proba(X_fusion)[:, 1]

    csv_rows = []
    for i, w in enumerate(kept_windows):
        ep = float(ecg_probs[i])
        pp = float(ppg_probs[i])
        fp = float(fusion_probs[i])
        csv_rows.append(
            {
                "subject_id": w["subject_id"],
                "seg_idx": w["seg_idx"],
                "sync_method": w["sync_method"],
                "startday": w["startday"],
                "starttime": w["starttime"],
                "t_ecg_start_s": round(w["t_ecg_start_s"], 3),
                "t_ecg_end_s": round(w["t_ecg_end_s"], 3),
                "label": w["label"],
                "af_interval_frac": round(w["af_interval_frac"], 4),
                "n_intervals": w["n_intervals"],
                "ecg_peaks": w["ecg_peaks_n"],
                "ppg_peaks": w["ppg_peaks_n"],
                "ecg_prob": round(ep, 6),
                "ppg_prob": round(pp, 6),
                "fusion_prob": round(fp, 6),
                "ecg_pred": int(ep >= 0.5),
                "ppg_pred": int(pp >= 0.5),
                "fusion_pred": int(fp >= 0.5),
            }
        )

    df_out = pd.DataFrame(csv_rows)
    csv_path = results_dir / "wrist_test_windows.csv"
    df_out.to_csv(csv_path, index=False)

    logger.log("\n=== Per-Subject Evaluation (Same Windows, Threshold = 0.5) ===")
    for sid in args.subjects:
        sub_df = df_out[df_out["subject_id"] == sid]
        st = subject_reject_stats[sid]
        n_af = int((sub_df["label"] == 1).sum())
        n_non = int((sub_df["label"] == 0).sum())
        logger.log(
            f"\nSubject {sid}: kept={len(sub_df)}, rejected={st['total_ppg_windows'] - len(sub_df)}, "
            f"AF={n_af}, non-AF={n_non}"
        )
        if len(sub_df) == 0:
            continue
        y_true = sub_df["label"].to_numpy()
        for mode in ("ecg", "ppg", "fusion"):
            logger.log(f"  {mode:<6s}: {format_eval_metrics(y_true, sub_df[f'{mode}_prob'].to_numpy())}")

    logger.log("\n=== Pooled Evaluation Across All Subjects ===")
    total_all = sum(st["total_ppg_windows"] for st in subject_reject_stats.values())
    y_all = df_out["label"].to_numpy()
    logger.log(
        f"Pooled: kept={len(df_out)}, rejected={total_all - len(df_out)}, "
        f"AF={int((y_all == 1).sum())}, non-AF={int((y_all == 0).sum())}"
    )
    for mode in ("ecg", "ppg", "fusion"):
        logger.log(f"  {mode:<6s}: {format_eval_metrics(y_all, df_out[f'{mode}_prob'].to_numpy())}")

    logger.log("\n=== Pooled Evaluation by PPG Sync Method ===")
    for sync_val in sorted(df_out["sync_method"].unique()):
        s_df = df_out[df_out["sync_method"] == sync_val]
        ys = s_df["label"].to_numpy()
        logger.log(
            f"Sync={sync_val} (kept={len(s_df)}, AF={int((ys == 1).sum())}, non-AF={int((ys == 0).sum())}):"
        )
        for mode in ("ecg", "ppg", "fusion"):
            logger.log(f"  {mode:<6s}: {format_eval_metrics(ys, s_df[f'{mode}_prob'].to_numpy())}")

    summary_path = results_dir / "wrist_test_summary.txt"
    logger.log(f"\nSaved window CSV to {csv_path}")
    logger.log(f"Saved summary to {summary_path}")
    summary_path.write_text(logger.text(), encoding="utf-8")


if __name__ == "__main__":
    main()
