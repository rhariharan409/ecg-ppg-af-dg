"""Preprocess MIMIC PERform AF WFDB recordings into 30 s paired ECG-PPG windows."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt
import wfdb

DATA_DIR = Path("data/raw/perform_af")
OUT_PATH = Path("data/processed/perform.npz")
TARGET_FS = 100
WINDOW_SEC = 30
TARGET_LEN = TARGET_FS * WINDOW_SEC
MAX_NAN_FRAC = 0.05
FLAT_EPS = 1e-6


def find_channel_index(sig_names: list[str], keyword: str) -> int:
    """Return index of first channel matching keyword (case-insensitive)."""
    kw = keyword.lower()
    for idx, name in enumerate(sig_names):
        if kw in name.lower():
            return idx
    raise ValueError(f"Channel matching '{keyword}' not found in {sig_names}")


def interpolate_nans(x: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaN values in a 1D signal (nearest-extrapolated at edges)."""
    mask = np.isnan(x)
    if not np.any(mask):
        return x.astype(np.float64, copy=True)
    valid = ~mask
    if not np.any(valid):
        raise ValueError("Cannot interpolate an all-NaN window.")
    out = x.astype(np.float64, copy=True)
    indices = np.arange(len(x))
    out[mask] = np.interp(indices[mask], indices[valid], out[valid])
    return out


def is_flat(x: np.ndarray, eps: float = FLAT_EPS) -> bool:
    """Return True if non-NaN signal values have near-zero variance or range."""
    valid = x[~np.isnan(x)]
    if valid.size < 2:
        return True
    return float(np.std(valid)) < eps or float(np.ptp(valid)) < eps


def zscore(x: np.ndarray) -> np.ndarray:
    """Z-score normalize a 1D array."""
    std = float(np.std(x))
    if std < FLAT_EPS:
        raise ValueError("Zero-std window encountered during z-score.")
    return ((x - float(np.mean(x))) / std).astype(np.float32)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / DATA_DIR
    out_path = project_root / OUT_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)

    hea_files = sorted(data_dir.rglob("*.hea"))
    if not hea_files:
        raise FileNotFoundError(f"No .hea files found under {data_dir}")

    ecg_sos = butter(4, [0.5, 40.0], btype="bandpass", fs=float(TARGET_FS), output="sos")
    ppg_sos = butter(4, [0.5, 8.0], btype="bandpass", fs=float(TARGET_FS), output="sos")

    ecg_windows: list[np.ndarray] = []
    ppg_windows: list[np.ndarray] = []
    labels: list[int] = []
    subject_ids: list[str] = []

    stats = {
        "records": 0,
        "total_windows": 0,
        "dropped_nan": 0,
        "dropped_flat": 0,
        "interpolated_windows": 0,
        "kept_windows": 0,
    }

    for hea_path in hea_files:
        stats["records"] += 1
        rec = wfdb.read_record(str(hea_path.with_suffix("")), layout="uniform")
        sig_names = [ch.logical.name for ch in rec.metadata.channels]
        ecg_idx = find_channel_index(sig_names, "ecg")
        ppg_idx = find_channel_index(sig_names, "ppg")

        fs = float(rec.metadata.fs)
        raw_win_len = int(round(WINDOW_SEC * fs))
        ratio = Fraction(TARGET_FS, int(round(fs)))
        up, down = ratio.numerator, ratio.denominator

        ecg_raw = rec.signals.values[:, ecg_idx]
        ppg_raw = rec.signals.values[:, ppg_idx]
        label = 0 if "non_af" in str(hea_path).lower() else 1
        sid = hea_path.stem

        n_full = len(ecg_raw) // raw_win_len
        kept_subj = 0
        for w_idx in range(n_full):
            stats["total_windows"] += 1
            s0 = w_idx * raw_win_len
            s1 = s0 + raw_win_len
            w_ecg = ecg_raw[s0:s1]
            w_ppg = ppg_raw[s0:s1]

            if np.isnan(w_ecg).mean() > MAX_NAN_FRAC or np.isnan(w_ppg).mean() > MAX_NAN_FRAC:
                stats["dropped_nan"] += 1
                continue
            if is_flat(w_ecg) or is_flat(w_ppg):
                stats["dropped_flat"] += 1
                continue

            had_nan = bool(np.isnan(w_ecg).any() or np.isnan(w_ppg).any())
            w_ecg_i = interpolate_nans(w_ecg)
            w_ppg_i = interpolate_nans(w_ppg)
            if had_nan:
                stats["interpolated_windows"] += 1

            # Resample 125 Hz -> 100 Hz (3750 -> 3000) then band-pass filter
            w_ecg_rs = resample_poly(w_ecg_i, up, down)
            w_ppg_rs = resample_poly(w_ppg_i, up, down)
            if len(w_ecg_rs) != TARGET_LEN or len(w_ppg_rs) != TARGET_LEN:
                raise RuntimeError(f"Unexpected resampled length {len(w_ecg_rs)}, {len(w_ppg_rs)}")

            w_ecg_f = sosfiltfilt(ecg_sos, w_ecg_rs)
            w_ppg_f = sosfiltfilt(ppg_sos, w_ppg_rs)

            if is_flat(w_ecg_f) or is_flat(w_ppg_f):
                stats["dropped_flat"] += 1
                continue

            ecg_windows.append(zscore(w_ecg_f))
            ppg_windows.append(zscore(w_ppg_f))
            labels.append(label)
            subject_ids.append(sid)
            stats["kept_windows"] += 1
            kept_subj += 1

        print(f"  {sid:26s} | label={label} | kept={kept_subj:2d}/{n_full}")

    ecg_arr = np.stack(ecg_windows, axis=0).astype(np.float32)
    ppg_arr = np.stack(ppg_windows, axis=0).astype(np.float32)
    label_arr = np.asarray(labels, dtype=np.int64)
    subj_arr = np.asarray(subject_ids)

    assert not np.isnan(ecg_arr).any() and not np.isnan(ppg_arr).any()

    np.savez_compressed(
        out_path,
        ecg=ecg_arr,
        ppg=ppg_arr,
        label=label_arr,
        subject_id=subj_arr,
    )

    print("\nPreprocessing summary:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"  AF windows    : {int((label_arr == 1).sum())} ({len(np.unique(subj_arr[label_arr == 1]))} subjects)")
    print(f"  non-AF windows: {int((label_arr == 0).sum())} ({len(np.unique(subj_arr[label_arr == 0]))} subjects)")
    print(f"  Saved {out_path} | ecg={ecg_arr.shape}, ppg={ppg_arr.shape}, label={label_arr.shape}")


if __name__ == "__main__":
    main()
