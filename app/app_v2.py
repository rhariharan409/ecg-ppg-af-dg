"""Improved Streamlit demo (v2) for multimodal ECG-PPG AF detection using frozen rhythm_v2 models."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys

import joblib
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt
import streamlit as st
import wfdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocess_perform import (  # noqa: E402
    MAX_NAN_FRAC,
    TARGET_FS,
    TARGET_LEN,
    WINDOW_SEC,
    find_channel_index,
    interpolate_nans,
    is_flat,
    zscore,
)
from rhythm_v2 import (  # noqa: E402
    detect_ecg_peaks_v2,
    detect_ppg_peaks,
    extract_interval_features,
)

RAW_PERFORM_DIR = PROJECT_ROOT / "data/raw/perform_af"
MODELS_DIR = PROJECT_ROOT / "app/models"
MIN_PEAKS_PER_WINDOW = 15  # <15 peaks in 30 s (<30 bpm) -> signal quality too low
MAX_CONSTANT_SEC = 3.0
CONSTANT_TOL = 1e-7
MAX_PEAK_DIFF_FRAC = 0.25
MIN_VALID_FS = 20.0
MAX_VALID_FS = 5000.0


@st.cache_resource
def load_frozen_models() -> dict[str, dict]:
    """Load frozen joblib models from app/models/ without retraining."""
    bundles = {}
    for mode in ("ecg", "ppg", "fusion"):
        path = MODELS_DIR / f"rhythm_{mode}.joblib"
        bundles[mode] = joblib.load(path)
    return bundles


def list_perform_records() -> dict[str, Path]:
    """Discover WFDB .hea records under data/raw/perform_af if present."""
    if not RAW_PERFORM_DIR.is_dir():
        return {}
    return {p.stem: p for p in sorted(RAW_PERFORM_DIR.rglob("*.hea"))}


def load_wfdb_signals(hea_path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Load ECG, PPG, and sampling rate from a WFDB record."""
    rec = wfdb.read_record(str(hea_path.with_suffix("")), layout="uniform")
    sig_names = [ch.logical.name for ch in rec.metadata.channels]
    ecg_idx = find_channel_index(sig_names, "ecg")
    ppg_idx = find_channel_index(sig_names, "ppg")
    fs = float(rec.metadata.fs)
    signals = rec.signals.values
    return signals[:, ecg_idx].astype(np.float64), signals[:, ppg_idx].astype(np.float64), fs


def has_constant_run(x: np.ndarray, fs: float, max_sec: float = MAX_CONSTANT_SEC, tol: float = CONSTANT_TOL) -> bool:
    """Return True if finite samples in x stay constant for more than max_sec seconds in a row."""
    if len(x) < 2:
        return True
    same = np.isfinite(x[:-1]) & np.isfinite(x[1:]) & (np.abs(np.diff(x)) <= tol)
    if not np.any(same):
        return False
    # Count longest consecutive run of True in `same` (run of k diffs = k+1 constant samples)
    padded = np.concatenate(([False], same, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]
    max_samples = int(np.max(ends - starts)) + 1
    return (max_samples / float(fs)) > max_sec


def parse_uploaded_csv(uploaded_file: object) -> tuple[np.ndarray, np.ndarray, str] | tuple[None, None, str]:
    """Validate and parse an uploaded CSV file cleanly without raising unhandled exceptions."""
    if getattr(uploaded_file, "size", None) == 0:
        return None, None, "Uploaded CSV file is empty."

    try:
        uploaded_file.seek(0)
        df_up = pd.read_csv(uploaded_file)
    except pd.errors.EmptyDataError:
        return None, None, "Uploaded CSV file is empty."
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        return None, None, f"Could not parse CSV file: {exc}"

    if df_up.empty:
        return None, None, "Uploaded CSV file contains no data rows."

    cols_lower = {str(c).lower().strip(): c for c in df_up.columns}
    missing = [col for col in ("ecg", "ppg") if col not in cols_lower]
    if missing:
        return None, None, f"Missing required column(s): {', '.join(missing)}. Found columns: {list(df_up.columns)}."

    parsed: dict[str, np.ndarray] = {}
    for key in ("ecg", "ppg"):
        series = df_up[cols_lower[key]]
        # Allow empty/NaN cells (handled by >5% NaN window filter), but reject non-numeric strings
        orig_na = series.isna()
        if series.dtype == object:
            stripped = series.astype(str).str.strip()
            orig_na = orig_na | (stripped == "")
        numeric = pd.to_numeric(series, errors="coerce")
        bad_non_numeric = (~orig_na) & numeric.isna()
        if bool(bad_non_numeric.any()):
            bad_examples = series[bad_non_numeric].astype(str).head(3).tolist()
            return None, None, f"Column '{key}' contains non-numeric values (e.g. {bad_examples})."
        arr = numeric.to_numpy(dtype=np.float64, copy=True)
        arr[np.isinf(arr)] = np.nan
        parsed[key] = arr

    return parsed["ecg"], parsed["ppg"], ""


def _rejected_row(w_idx: int, t_start: int, t_end: int, reason: str) -> dict:
    return {
        "window": w_idx + 1,
        "time_range": f"{t_start}-{t_end} s",
        "status": "signal quality too low",
        "confidence": "rejected",
        "reason": reason,
        "ecg_peaks_n": 0,
        "ppg_peaks_n": 0,
        "ecg_prob": None,
        "ppg_prob": None,
        "fusion_prob": None,
        "ecg_proc": None,
        "ppg_proc": None,
        "ecg_peaks": np.array([], dtype=np.int64),
        "ppg_peaks": np.array([], dtype=np.int64),
    }


def preprocess_and_score(
    ecg_raw: np.ndarray,
    ppg_raw: np.ndarray,
    fs: float,
    models: dict[str, dict],
) -> list[dict]:
    """Apply exact preprocess_perform windowing/filtering and rhythm_v2 peak/feature inference."""
    if not np.isfinite(fs) or fs < MIN_VALID_FS or fs > MAX_VALID_FS:
        raise ValueError(f"Sampling rate must be between {MIN_VALID_FS:g} and {MAX_VALID_FS:g} Hz.")

    raw_win_len = int(round(WINDOW_SEC * fs))
    if raw_win_len <= 0 or len(ecg_raw) < raw_win_len or len(ppg_raw) < raw_win_len:
        return []

    ratio = Fraction(TARGET_FS / fs).limit_denominator(1000)
    up, down = ratio.numerator, ratio.denominator
    ecg_sos = butter(4, [0.5, 40.0], btype="bandpass", fs=float(TARGET_FS), output="sos")
    ppg_sos = butter(4, [0.5, 8.0], btype="bandpass", fs=float(TARGET_FS), output="sos")

    n_full = min(len(ecg_raw), len(ppg_raw)) // raw_win_len
    results: list[dict] = []

    for w_idx in range(n_full):
        s0 = w_idx * raw_win_len
        s1 = s0 + raw_win_len
        w_ecg = ecg_raw[s0:s1]
        w_ppg = ppg_raw[s0:s1]

        t_start = w_idx * WINDOW_SEC
        t_end = (w_idx + 1) * WINDOW_SEC

        if np.isnan(w_ecg).mean() > MAX_NAN_FRAC or np.isnan(w_ppg).mean() > MAX_NAN_FRAC:
            results.append(_rejected_row(w_idx, t_start, t_end, ">5% NaN samples"))
            continue

        if is_flat(w_ecg) or is_flat(w_ppg):
            results.append(_rejected_row(w_idx, t_start, t_end, "flat raw signal"))
            continue

        if has_constant_run(w_ecg, fs) or has_constant_run(w_ppg, fs):
            results.append(_rejected_row(w_idx, t_start, t_end, f"constant signal >{MAX_CONSTANT_SEC:g} s"))
            continue

        w_ecg_i = interpolate_nans(w_ecg)
        w_ppg_i = interpolate_nans(w_ppg)

        w_ecg_rs = resample_poly(w_ecg_i, up, down)
        w_ppg_rs = resample_poly(w_ppg_i, up, down)
        if len(w_ecg_rs) != TARGET_LEN:
            w_ecg_rs = np.interp(
                np.linspace(0, len(w_ecg_rs) - 1, TARGET_LEN),
                np.arange(len(w_ecg_rs)),
                w_ecg_rs,
            )
        if len(w_ppg_rs) != TARGET_LEN:
            w_ppg_rs = np.interp(
                np.linspace(0, len(w_ppg_rs) - 1, TARGET_LEN),
                np.arange(len(w_ppg_rs)),
                w_ppg_rs,
            )

        w_ecg_f = sosfiltfilt(ecg_sos, w_ecg_rs)
        w_ppg_f = sosfiltfilt(ppg_sos, w_ppg_rs)

        if is_flat(w_ecg_f) or is_flat(w_ppg_f):
            results.append(_rejected_row(w_idx, t_start, t_end, "flat filtered signal"))
            continue

        w_ecg_z = zscore(w_ecg_f)
        w_ppg_z = zscore(w_ppg_f)

        e_peaks = detect_ecg_peaks_v2(w_ecg_z.astype(np.float64))
        p_peaks = detect_ppg_peaks(w_ppg_z.astype(np.float64))
        e_feats = extract_interval_features(e_peaks)
        p_feats = extract_interval_features(p_peaks)

        ecg_ok = len(e_peaks) >= MIN_PEAKS_PER_WINDOW and not np.isnan(e_feats).any()
        ppg_ok = len(p_peaks) >= MIN_PEAKS_PER_WINDOW and not np.isnan(p_feats).any()

        ecg_prob = (
            float(models["ecg"]["model"].predict_proba(e_feats.reshape(1, -1))[0, 1])
            if ecg_ok
            else None
        )
        ppg_prob = (
            float(models["ppg"]["model"].predict_proba(p_feats.reshape(1, -1))[0, 1])
            if ppg_ok
            else None
        )

        if ecg_ok and ppg_ok:
            fusion_feats = np.hstack([e_feats, p_feats]).reshape(1, -1)
            fusion_prob = float(models["fusion"]["model"].predict_proba(fusion_feats)[0, 1])
            pred_label = "AF" if fusion_prob >= 0.5 else "non-AF"

            peak_diff_frac = abs(len(e_peaks) - len(p_peaks)) / float(max(len(e_peaks), len(p_peaks)))
            if peak_diff_frac > MAX_PEAK_DIFF_FRAC:
                confidence = "low confidence"
                status = f"{pred_label} (low confidence)"
                reason = f"ECG/PPG peaks differ by {peak_diff_frac * 100:.1f}% (>25%)"
            else:
                confidence = "ok"
                status = pred_label
                reason = "ok"
        else:
            fusion_prob = None
            confidence = "rejected"
            status = "signal quality too low"
            low_parts = []
            if not ecg_ok:
                low_parts.append(f"ECG peaks={len(e_peaks)}")
            if not ppg_ok:
                low_parts.append(f"PPG peaks={len(p_peaks)}")
            reason = ", ".join(low_parts)

        results.append(
            {
                "window": w_idx + 1,
                "time_range": f"{t_start}-{t_end} s",
                "status": status,
                "confidence": confidence,
                "reason": reason,
                "ecg_peaks_n": int(len(e_peaks)),
                "ppg_peaks_n": int(len(p_peaks)),
                "ecg_prob": ecg_prob,
                "ppg_prob": ppg_prob,
                "fusion_prob": fusion_prob,
                "ecg_proc": w_ecg_z,
                "ppg_proc": w_ppg_z,
                "ecg_peaks": e_peaks,
                "ppg_peaks": p_peaks,
            }
        )

    return results


def plot_window(win_row: dict, title_prefix: str) -> plt.Figure:
    """Plot 30 s preprocessed ECG and PPG with detected peaks on a shared time axis."""
    fig = plt.figure(figsize=(12, 5.5), constrained_layout=True)
    gs = gridspec.GridSpec(2, 1, figure=fig, hspace=0.14)
    ax_e = fig.add_subplot(gs[0, 0])
    ax_p = fig.add_subplot(gs[1, 0], sharex=ax_e)

    t = np.arange(TARGET_LEN) / float(TARGET_FS)
    e_sig = win_row["ecg_proc"]
    p_sig = win_row["ppg_proc"]
    e_peaks = win_row["ecg_peaks"]
    p_peaks = win_row["ppg_peaks"]

    if e_sig is not None:
        ax_e.plot(t, e_sig, color="#1f77b4", linewidth=0.8)
        if len(e_peaks) > 0:
            ax_e.plot(t[e_peaks], e_sig[e_peaks], "ro", markersize=4, label=f"R-peaks ({len(e_peaks)})")
            ax_e.legend(loc="upper right")
    else:
        ax_e.text(0.5, 0.5, f"ECG: {win_row['status']} ({win_row['reason']})", ha="center", va="center", transform=ax_e.transAxes)
    ax_e.set_ylabel("ECG (z)")
    ax_e.set_title(f"{title_prefix} — Window {win_row['window']} ({win_row['time_range']})", fontweight="bold")
    ax_e.grid(True, alpha=0.25)
    plt.setp(ax_e.get_xticklabels(), visible=False)

    if p_sig is not None:
        ax_p.plot(t, p_sig, color="#2ca02c", linewidth=0.9)
        if len(p_peaks) > 0:
            ax_p.plot(t[p_peaks], p_sig[p_peaks], "ro", markersize=4, label=f"PPG peaks ({len(p_peaks)})")
            ax_p.legend(loc="upper right")
    else:
        ax_p.text(0.5, 0.5, f"PPG: {win_row['status']} ({win_row['reason']})", ha="center", va="center", transform=ax_p.transAxes)
    ax_p.set_ylabel("PPG (z)")
    ax_p.set_xlabel("Time (s)")
    ax_p.set_xlim(0, WINDOW_SEC)
    ax_p.grid(True, alpha=0.25)
    return fig


def format_prob(val: float | None) -> str:
    return "signal quality too low" if val is None else f"{val:.3f}"


def main() -> None:
    st.set_page_config(page_title="ECG-PPG AF Detection Demo v2", layout="wide")
    st.title("Domain-Generalised Multimodal ECG-PPG AF Detection (v2)")
    st.warning(
        "Research prototype, not for medical diagnosis. Trained on 35 ICU patients. "
        "Wearable test: missed about 1 in 3 AF windows (one AF subject)."
    )

    models = load_frozen_models()
    records = list_perform_records()

    source_options = ["MIMIC PERform AF record", "Upload CSV"] if records else ["Upload CSV"]
    source = st.sidebar.radio("Input source", source_options)

    ecg_raw: np.ndarray | None = None
    ppg_raw: np.ndarray | None = None
    fs: float = 125.0
    record_label = ""

    if source == "MIMIC PERform AF record":
        selected_name = st.sidebar.selectbox("Select MIMIC PERform record", list(records.keys()))
        ecg_raw, ppg_raw, fs = load_wfdb_signals(records[selected_name])
        record_label = selected_name
        st.sidebar.caption(f"Loaded {selected_name} at {fs:g} Hz ({len(ecg_raw) / fs:.1f} s)")
    else:
        uploaded = st.sidebar.file_uploader("Upload CSV (columns: ecg, ppg)", type=["csv"])
        fs = float(st.sidebar.number_input("Sampling rate (Hz)", value=100.0, step=1.0))
        if not np.isfinite(fs) or fs < MIN_VALID_FS or fs > MAX_VALID_FS:
            st.error(
                f"Invalid sampling rate ({fs:g} Hz). Please enter a sampling rate between "
                f"{MIN_VALID_FS:g} and {MAX_VALID_FS:g} Hz."
            )
            return
        if uploaded is not None:
            ecg_raw, ppg_raw, err_msg = parse_uploaded_csv(uploaded)
            if err_msg:
                st.error(err_msg)
                return
            record_label = uploaded.name

    if ecg_raw is None or ppg_raw is None:
        st.info("Select a record or upload a CSV file with 'ecg' and 'ppg' columns (at least 30 s).")
        return

    raw_win_len = int(round(WINDOW_SEC * fs))
    min_len = min(len(ecg_raw), len(ppg_raw))
    if min_len < raw_win_len:
        st.error(
            f"Recording is shorter than {WINDOW_SEC} s at {fs:g} Hz "
            f"({min_len / fs:.1f} s / {min_len} samples found; need at least {raw_win_len} samples)."
        )
        return

    windows = preprocess_and_score(ecg_raw, ppg_raw, fs, models)
    if not windows:
        st.error(f"Could not extract any full {WINDOW_SEC} s windows at {fs:g} Hz.")
        return

    analysed = [w for w in windows if w["fusion_prob"] is not None]
    rejected = [w for w in windows if w["fusion_prob"] is None]
    low_conf = [w for w in analysed if w["confidence"] == "low confidence"]
    flagged_af = [w for w in analysed if w["fusion_prob"] >= 0.5]

    too_many_rejected = len(rejected) > (len(windows) / 2.0) or len(analysed) == 0
    if too_many_rejected:
        overall_text = "Not enough good signal"
        st.error(
            f"Overall result: Not enough good signal ({len(rejected)}/{len(windows)} windows rejected)."
        )
    else:
        share_af = len(flagged_af) / len(analysed) * 100.0
        overall_text = f"{share_af:.1f}% ({len(flagged_af)}/{len(analysed)})"
        st.info(
            f"Overall result: {share_af:.1f}% of analysed windows flagged AF "
            f"({len(flagged_af)}/{len(analysed)}; {len(low_conf)} low confidence, {len(rejected)} rejected)."
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Windows Analysed", len(analysed))
    c2.metric("Rejected", len(rejected))
    c3.metric("Low Confidence", len(low_conf))
    c4.metric("Share Flagged AF", overall_text)

    table_df = pd.DataFrame(
        [
            {
                "Window": w["window"],
                "Time": w["time_range"],
                "ECG Peaks": w["ecg_peaks_n"],
                "PPG Peaks": w["ppg_peaks_n"],
                "ECG AF Prob": format_prob(w["ecg_prob"]),
                "PPG AF Prob": format_prob(w["ppg_prob"]),
                "Fusion AF Prob": format_prob(w["fusion_prob"]),
                "Confidence": w["confidence"],
                "Prediction": w["status"],
                "Notes": w["reason"],
            }
            for w in windows
        ]
    )

    st.subheader(f"Per-Window Predictions — {record_label}")
    csv_stem = Path(record_label).stem if record_label else "results"
    st.download_button(
        label="Download per-window results (CSV)",
        data=table_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{csv_stem}_af_results.csv",
        mime="text/csv",
    )
    st.dataframe(table_df, width="stretch", hide_index=True)

    st.subheader("Window Signal & Peak Inspection")
    win_num = st.slider("Select 30 s window", min_value=1, max_value=len(windows), value=1)
    chosen = windows[win_num - 1]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ECG AF Prob", format_prob(chosen["ecg_prob"]))
    m2.metric("PPG AF Prob", format_prob(chosen["ppg_prob"]))
    m3.metric("Fusion AF Prob", format_prob(chosen["fusion_prob"]))
    m4.metric("Window Status", chosen["status"])

    fig = plot_window(chosen, record_label)
    st.pyplot(fig)
    plt.close(fig)


if __name__ == "__main__":
    main()
