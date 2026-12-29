"""Streamlit demo (v3) adding experimental single-line plot image upload to app_v2."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys

import joblib
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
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
MIN_IMAGE_COVERAGE = 0.90
IMAGE_EXPERIMENTAL_LABEL = "experimental: image input, not accuracy-tested"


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


def has_constant_run(
    x: np.ndarray, fs: float, max_sec: float = MAX_CONSTANT_SEC, tol: float = CONSTANT_TOL
) -> bool:
    """Return True if finite samples in x stay constant for more than max_sec seconds in a row."""
    if len(x) < 2:
        return True
    same = np.isfinite(x[:-1]) & np.isfinite(x[1:]) & (np.abs(np.diff(x)) <= tol)
    if not np.any(same):
        return False
    padded = np.concatenate(([False], same, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]
    max_samples = int(np.max(ends - starts)) + 1
    return (max_samples / float(fs)) > max_sec


def parse_uploaded_csv(
    uploaded_file: object,
) -> tuple[np.ndarray, np.ndarray, str] | tuple[None, None, str]:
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


def extract_trace_from_image(
    img: Image.Image,
    crop_pct: tuple[int, int, int, int],
    duration_s: float,
) -> tuple[np.ndarray | None, Image.Image | None, float, str]:
    """Extract a 100 Hz 1D signal trace from a cropped single-line plot image using Pillow + numpy."""
    if not np.isfinite(duration_s) or duration_s < float(WINDOW_SEC):
        return None, None, 0.0, f"Image duration must be at least {WINDOW_SEC} s (got {duration_s:g} s)."

    left_p, right_p, top_p, bottom_p = crop_pct
    if right_p <= left_p or bottom_p <= top_p:
        return None, None, 0.0, "Invalid crop bounds: right must exceed left and bottom must exceed top."

    rgb = img.convert("RGB")
    w_full, h_full = rgb.size
    x0 = int(round(w_full * left_p / 100.0))
    x1 = int(round(w_full * right_p / 100.0))
    y0 = int(round(h_full * top_p / 100.0))
    y1 = int(round(h_full * bottom_p / 100.0))
    if x1 - x0 < 30 or y1 - y0 < 10:
        return None, None, 0.0, "Cropped plot region is too small (need at least 30x10 pixels)."

    cropped = rgb.crop((x0, y0, x1, y1))
    arr = np.asarray(cropped, dtype=np.float32)  # (H, W, 3)
    h, w, _ = arr.shape

    # Separate line from background and faint gridlines via distance from median background color
    bg = np.median(arr, axis=(0, 1))
    dist = np.linalg.norm(arr - bg, axis=2)

    p99 = float(np.percentile(dist, 99.0))
    if p99 < 25.0:
        return None, cropped, 0.0, "No visible trace detected inside the cropped plot area."

    # Threshold separates trace pixels from background & faint gridlines; also suppress full-row horizontal lines
    thresh = max(30.0, 0.45 * p99)
    fg_mask = dist >= thresh
    row_density = fg_mask.mean(axis=1)
    fg_mask[row_density > 0.65, :] = False

    trace = np.full(w, np.nan, dtype=np.float64)
    for col in range(w):
        ys = np.where(fg_mask[:, col])[0]
        if ys.size > 0:
            # Flip y-axis so top of image = higher signal value
            y_centroid = float(np.average(ys, weights=dist[ys, col]))
            trace[col] = float((h - 1) - y_centroid)

    coverage = float(np.isfinite(trace).mean())
    if coverage < MIN_IMAGE_COVERAGE:
        return (
            None,
            cropped,
            coverage,
            f"Trace covers only {coverage * 100:.1f}% of columns (<90% required). Adjust crop sliders to isolate the plot trace.",
        )

    trace_interp = interpolate_nans(trace)
    n_target = int(round(duration_s * TARGET_FS))
    resampled = np.interp(
        np.linspace(0.0, float(w - 1), n_target),
        np.arange(w, dtype=np.float64),
        trace_interp,
    )
    return resampled, cropped, coverage, ""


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


def _preprocess_single_window(
    w_sig: np.ndarray,
    fs: float,
    up: int,
    down: int,
    sos: np.ndarray,
) -> tuple[np.ndarray | None, str | None]:
    if np.isnan(w_sig).mean() > MAX_NAN_FRAC:
        return None, ">5% NaN samples"
    if is_flat(w_sig):
        return None, "flat raw signal"
    if has_constant_run(w_sig, fs):
        return None, f"constant signal >{MAX_CONSTANT_SEC:g} s"

    w_i = interpolate_nans(w_sig)
    w_rs = w_i if (up == 1 and down == 1) else resample_poly(w_i, up, down)
    if len(w_rs) != TARGET_LEN:
        w_rs = np.interp(
            np.linspace(0, len(w_rs) - 1, TARGET_LEN),
            np.arange(len(w_rs)),
            w_rs,
        )
    w_f = sosfiltfilt(sos, w_rs)
    if is_flat(w_f):
        return None, "flat filtered signal"
    return zscore(w_f), None


def preprocess_and_score(
    ecg_raw: np.ndarray | None,
    ppg_raw: np.ndarray | None,
    ecg_fs: float,
    ppg_fs: float,
    models: dict[str, dict],
) -> list[dict]:
    """Apply preprocess_perform windowing/filtering and rhythm_v2 inference for paired or single signals."""
    if ecg_raw is None and ppg_raw is None:
        return []

    has_ecg = ecg_raw is not None
    has_ppg = ppg_raw is not None

    if has_ecg and (not np.isfinite(ecg_fs) or ecg_fs < MIN_VALID_FS or ecg_fs > MAX_VALID_FS):
        raise ValueError(f"ECG sampling rate must be between {MIN_VALID_FS:g} and {MAX_VALID_FS:g} Hz.")
    if has_ppg and (not np.isfinite(ppg_fs) or ppg_fs < MIN_VALID_FS or ppg_fs > MAX_VALID_FS):
        raise ValueError(f"PPG sampling rate must be between {MIN_VALID_FS:g} and {MAX_VALID_FS:g} Hz.")

    ecg_win_len = int(round(WINDOW_SEC * ecg_fs)) if has_ecg else 0
    ppg_win_len = int(round(WINDOW_SEC * ppg_fs)) if has_ppg else 0

    n_ecg = (len(ecg_raw) // ecg_win_len) if has_ecg and ecg_win_len > 0 else None
    n_ppg = (len(ppg_raw) // ppg_win_len) if has_ppg and ppg_win_len > 0 else None
    if has_ecg and has_ppg:
        n_full = min(n_ecg, n_ppg)
    elif has_ecg:
        n_full = int(n_ecg or 0)
    else:
        n_full = int(n_ppg or 0)

    if n_full <= 0:
        return []

    ecg_ratio = Fraction(TARGET_FS / ecg_fs).limit_denominator(1000) if has_ecg else Fraction(1, 1)
    ppg_ratio = Fraction(TARGET_FS / ppg_fs).limit_denominator(1000) if has_ppg else Fraction(1, 1)
    ecg_sos = butter(4, [0.5, 40.0], btype="bandpass", fs=float(TARGET_FS), output="sos")
    ppg_sos = butter(4, [0.5, 8.0], btype="bandpass", fs=float(TARGET_FS), output="sos")

    results: list[dict] = []
    for w_idx in range(n_full):
        t_start = w_idx * WINDOW_SEC
        t_end = (w_idx + 1) * WINDOW_SEC

        w_ecg_z = None
        w_ppg_z = None
        reject_reasons: list[str] = []

        if has_ecg:
            w_ecg = ecg_raw[w_idx * ecg_win_len : (w_idx + 1) * ecg_win_len]
            w_ecg_z, err_e = _preprocess_single_window(
                w_ecg, ecg_fs, ecg_ratio.numerator, ecg_ratio.denominator, ecg_sos
            )
            if err_e:
                reject_reasons.append(f"ECG {err_e}")

        if has_ppg:
            w_ppg = ppg_raw[w_idx * ppg_win_len : (w_idx + 1) * ppg_win_len]
            w_ppg_z, err_p = _preprocess_single_window(
                w_ppg, ppg_fs, ppg_ratio.numerator, ppg_ratio.denominator, ppg_sos
            )
            if err_p:
                reject_reasons.append(f"PPG {err_p}")

        if reject_reasons:
            results.append(_rejected_row(w_idx, t_start, t_end, "; ".join(reject_reasons)))
            continue

        e_peaks = detect_ecg_peaks_v2(w_ecg_z.astype(np.float64)) if has_ecg else np.array([], dtype=np.int64)
        p_peaks = detect_ppg_peaks(w_ppg_z.astype(np.float64)) if has_ppg else np.array([], dtype=np.int64)

        e_feats = extract_interval_features(e_peaks) if has_ecg else None
        p_feats = extract_interval_features(p_peaks) if has_ppg else None

        ecg_ok = (len(e_peaks) >= MIN_PEAKS_PER_WINDOW and not np.isnan(e_feats).any()) if has_ecg else False
        ppg_ok = (len(p_peaks) >= MIN_PEAKS_PER_WINDOW and not np.isnan(p_feats).any()) if has_ppg else False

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

        if has_ecg and has_ppg:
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
        elif has_ecg:
            fusion_prob = None
            if ecg_ok:
                confidence = "ok"
                status = "AF" if ecg_prob >= 0.5 else "non-AF"
                reason = "ECG-only model"
            else:
                confidence = "rejected"
                status = "signal quality too low"
                reason = f"ECG peaks={len(e_peaks)}"
        else:
            fusion_prob = None
            if ppg_ok:
                confidence = "ok"
                status = "AF" if ppg_prob >= 0.5 else "non-AF"
                reason = "PPG-only model"
            else:
                confidence = "rejected"
                status = "signal quality too low"
                reason = f"PPG peaks={len(p_peaks)}"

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


def plot_window(win_row: dict, title_prefix: str, show_ecg: bool = True, show_ppg: bool = True) -> plt.Figure:
    """Plot 30 s preprocessed ECG and/or PPG with detected peaks on a shared time axis."""
    n_rows = int(show_ecg) + int(show_ppg)
    fig = plt.figure(figsize=(12, 3.0 * n_rows + 0.5), constrained_layout=True)
    gs = gridspec.GridSpec(n_rows, 1, figure=fig, hspace=0.16)
    t = np.arange(TARGET_LEN) / float(TARGET_FS)

    axes = []
    row_idx = 0
    if show_ecg:
        ax_e = fig.add_subplot(gs[row_idx, 0])
        axes.append(ax_e)
        e_sig = win_row["ecg_proc"]
        e_peaks = win_row["ecg_peaks"]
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
        ax_e.set_xlim(0, WINDOW_SEC)
        if show_ppg:
            plt.setp(ax_e.get_xticklabels(), visible=False)
        else:
            ax_e.set_xlabel("Time (s)")
        row_idx += 1

    if show_ppg:
        ax_p = fig.add_subplot(gs[row_idx, 0], sharex=axes[0] if axes else None)
        p_sig = win_row["ppg_proc"]
        p_peaks = win_row["ppg_peaks"]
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
        if not show_ecg:
            ax_p.set_title(f"{title_prefix} — Window {win_row['window']} ({win_row['time_range']})", fontweight="bold")
        ax_p.grid(True, alpha=0.25)

    return fig


def format_prob(val: float | None, not_used: str = "signal quality too low") -> str:
    return not_used if val is None else f"{val:.3f}"


def main() -> None:
    st.set_page_config(page_title="ECG-PPG AF Detection Demo v3", layout="wide")
    st.title("Domain-Generalised Multimodal ECG-PPG AF Detection (v3)")
    st.warning(
        "Research prototype, not for medical diagnosis. Trained on 35 ICU patients. "
        "Wearable test: missed about 1 in 3 AF windows (one AF subject)."
    )

    models = load_frozen_models()
    records = list_perform_records()

    source_options = ["MIMIC PERform AF record", "Upload CSV", "Upload image"] if records else ["Upload CSV", "Upload image"]
    source = st.sidebar.radio("Input source", source_options)

    ecg_raw: np.ndarray | None = None
    ppg_raw: np.ndarray | None = None
    ecg_fs: float = 125.0
    ppg_fs: float = 125.0
    record_label = ""
    is_image_mode = False

    if source == "MIMIC PERform AF record":
        selected_name = st.sidebar.selectbox("Select MIMIC PERform record", list(records.keys()))
        ecg_raw, ppg_raw, ecg_fs = load_wfdb_signals(records[selected_name])
        ppg_fs = ecg_fs
        record_label = selected_name
        st.sidebar.caption(f"Loaded {selected_name} at {ecg_fs:g} Hz ({len(ecg_raw) / ecg_fs:.1f} s)")
    elif source == "Upload CSV":
        uploaded = st.sidebar.file_uploader("Upload CSV (columns: ecg, ppg)", type=["csv"])
        fs = float(st.sidebar.number_input("Sampling rate (Hz)", value=100.0, step=1.0))
        if not np.isfinite(fs) or fs < MIN_VALID_FS or fs > MAX_VALID_FS:
            st.error(
                f"Invalid sampling rate ({fs:g} Hz). Please enter a sampling rate between "
                f"{MIN_VALID_FS:g} and {MAX_VALID_FS:g} Hz."
            )
            return
        ecg_fs = ppg_fs = fs
        if uploaded is not None:
            ecg_raw, ppg_raw, err_msg = parse_uploaded_csv(uploaded)
            if err_msg:
                st.error(err_msg)
                return
            record_label = uploaded.name
    else:
        is_image_mode = True
        st.info(IMAGE_EXPERIMENTAL_LABEL)

        up_ecg_img = st.sidebar.file_uploader("Upload ECG plot image (optional)", type=["png", "jpg", "jpeg"], key="ecg_img")
        ecg_dur = float(st.sidebar.number_input("ECG duration in seconds", value=30.0, step=5.0, key="ecg_dur"))
        up_ppg_img = st.sidebar.file_uploader("Upload PPG plot image (optional)", type=["png", "jpg", "jpeg"], key="ppg_img")
        ppg_dur = float(st.sidebar.number_input("PPG duration in seconds", value=30.0, step=5.0, key="ppg_dur"))

        if up_ecg_img is None and up_ppg_img is None:
            st.info("Upload an ECG image, a PPG image, or both from the sidebar (each at least 30 s).")
            return

        if up_ecg_img is not None:
            st.sidebar.markdown("**ECG Crop (%)**")
            e_l = st.sidebar.slider("ECG Left %", 0, 99, 0, key="ecg_l")
            e_r = st.sidebar.slider("ECG Right %", 1, 100, 100, key="ecg_r")
            e_t = st.sidebar.slider("ECG Top %", 0, 99, 0, key="ecg_t")
            e_b = st.sidebar.slider("ECG Bottom %", 1, 100, 100, key="ecg_b")

            try:
                pil_ecg = Image.open(up_ecg_img)
            except Exception as exc:
                st.error(f"Could not read ECG image: {exc}")
                return
            ecg_raw, e_crop, e_cov, e_err = extract_trace_from_image(pil_ecg, (e_l, e_r, e_t, e_b), ecg_dur)
            if e_crop is not None:
                st.image(e_crop, caption=f"Cropped ECG image (trace column coverage: {e_cov * 100:.1f}%)")
            if e_err:
                st.error(f"ECG image error: {e_err}")
                return
            ecg_fs = float(TARGET_FS)

        if up_ppg_img is not None:
            st.sidebar.markdown("**PPG Crop (%)**")
            p_l = st.sidebar.slider("PPG Left %", 0, 99, 0, key="ppg_l")
            p_r = st.sidebar.slider("PPG Right %", 1, 100, 100, key="ppg_r")
            p_t = st.sidebar.slider("PPG Top %", 0, 99, 0, key="ppg_t")
            p_b = st.sidebar.slider("PPG Bottom %", 1, 100, 100, key="ppg_b")

            try:
                pil_ppg = Image.open(up_ppg_img)
            except Exception as exc:
                st.error(f"Could not read PPG image: {exc}")
                return
            ppg_raw, p_crop, p_cov, p_err = extract_trace_from_image(pil_ppg, (p_l, p_r, p_t, p_b), ppg_dur)
            if p_crop is not None:
                st.image(p_crop, caption=f"Cropped PPG image (trace column coverage: {p_cov * 100:.1f}%)")
            if p_err:
                st.error(f"PPG image error: {p_err}")
                return
            ppg_fs = float(TARGET_FS)

        names = [f.name for f in (up_ecg_img, up_ppg_img) if f is not None]
        record_label = " + ".join(names)

    if ecg_raw is None and ppg_raw is None:
        st.info("Select a record, upload a CSV file, or upload plot image(s).")
        return

    if ecg_raw is not None:
        e_req = int(round(WINDOW_SEC * ecg_fs))
        if len(ecg_raw) < e_req:
            st.error(
                f"ECG recording is shorter than {WINDOW_SEC} s at {ecg_fs:g} Hz "
                f"({len(ecg_raw) / ecg_fs:.1f} s / {len(ecg_raw)} samples found; need at least {e_req})."
            )
            return
    if ppg_raw is not None:
        p_req = int(round(WINDOW_SEC * ppg_fs))
        if len(ppg_raw) < p_req:
            st.error(
                f"PPG recording is shorter than {WINDOW_SEC} s at {ppg_fs:g} Hz "
                f"({len(ppg_raw) / ppg_fs:.1f} s / {len(ppg_raw)} samples found; need at least {p_req})."
            )
            return

    windows = preprocess_and_score(ecg_raw, ppg_raw, ecg_fs, ppg_fs, models)
    if not windows:
        st.error(f"Could not extract any full {WINDOW_SEC} s windows.")
        return

    has_ecg = ecg_raw is not None
    has_ppg = ppg_raw is not None
    if has_ecg and has_ppg:
        active_model_label = "Fusion"
        def get_active_prob(w: dict) -> float | None:
            return w["fusion_prob"]
    elif has_ecg:
        active_model_label = "ECG-only"
        def get_active_prob(w: dict) -> float | None:
            return w["ecg_prob"]
    else:
        active_model_label = "PPG-only"
        def get_active_prob(w: dict) -> float | None:
            return w["ppg_prob"]

    analysed = [w for w in windows if get_active_prob(w) is not None]
    rejected = [w for w in windows if get_active_prob(w) is None]
    low_conf = [w for w in analysed if w["confidence"] == "low confidence"]
    flagged_af = [w for w in analysed if get_active_prob(w) >= 0.5]

    too_many_rejected = len(rejected) > (len(windows) / 2.0) or len(analysed) == 0
    tag_suffix = f" ({IMAGE_EXPERIMENTAL_LABEL})" if is_image_mode else ""

    if too_many_rejected:
        overall_text = "Not enough good signal"
        st.error(
            f"Overall result ({active_model_label}): Not enough good signal "
            f"({len(rejected)}/{len(windows)} windows rejected){tag_suffix}."
        )
    else:
        share_af = len(flagged_af) / len(analysed) * 100.0
        overall_text = f"{share_af:.1f}% ({len(flagged_af)}/{len(analysed)})"
        st.info(
            f"Overall result ({active_model_label}): {share_af:.1f}% of analysed windows flagged AF "
            f"({len(flagged_af)}/{len(analysed)}; {len(low_conf)} low confidence, {len(rejected)} rejected)"
            f"{tag_suffix}."
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Windows Analysed", len(analysed))
    c2.metric("Rejected", len(rejected))
    c3.metric("Low Confidence", len(low_conf))
    c4.metric(f"Share Flagged AF ({active_model_label})", overall_text)

    table_rows = []
    for w in windows:
        row_d = {
            "Window": w["window"],
            "Time": w["time_range"],
            "ECG Peaks": w["ecg_peaks_n"] if has_ecg else "N/A",
            "PPG Peaks": w["ppg_peaks_n"] if has_ppg else "N/A",
            "ECG AF Prob": format_prob(w["ecg_prob"]) if has_ecg else "N/A",
            "PPG AF Prob": format_prob(w["ppg_prob"]) if has_ppg else "N/A",
            "Fusion AF Prob": format_prob(w["fusion_prob"]) if (has_ecg and has_ppg) else "N/A",
            "Confidence": w["confidence"],
            "Prediction": w["status"],
            "Notes": w["reason"],
        }
        if is_image_mode:
            row_d["Mode Label"] = IMAGE_EXPERIMENTAL_LABEL
        table_rows.append(row_d)
    table_df = pd.DataFrame(table_rows)

    st.subheader(f"Per-Window Predictions — {record_label}")
    csv_stem = Path(record_label.split(" + ")[0]).stem if record_label else "results"
    st.download_button(
        label="Download per-window results (CSV)",
        data=table_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{csv_stem}_af_results.csv",
        mime="text/csv",
    )
    st.dataframe(table_df, width="stretch", hide_index=True)

    st.subheader("Window Signal & Peak Inspection")
    win_num = st.slider("Select 30 s window", min_value=1, max_value=len(windows), value=1) if len(windows) > 1 else 1
    chosen = windows[win_num - 1]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ECG AF Prob", format_prob(chosen["ecg_prob"]) if has_ecg else "N/A")
    m2.metric("PPG AF Prob", format_prob(chosen["ppg_prob"]) if has_ppg else "N/A")
    m3.metric("Fusion AF Prob", format_prob(chosen["fusion_prob"]) if (has_ecg and has_ppg) else "N/A")
    m4.metric("Window Status", chosen["status"])

    fig = plot_window(chosen, record_label, show_ecg=has_ecg, show_ppg=has_ppg)
    st.pyplot(fig)
    plt.close(fig)


if __name__ == "__main__":
    main()
