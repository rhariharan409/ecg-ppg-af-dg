"""Google Colab script to download and inspect the 3 smallest complete subjects
from Zenodo record 23921320 (Long-term ECG and wrist PPG with AF annotations).

Usage in Colab:
    python src/colab_wrist_subset.py
"""

from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
import time
from typing import Any

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import requests

ZENODO_API_URL = "https://zenodo.org/api/records/23921320"
DEFAULT_RAW_DIR = Path("/content/wrist_raw")
PLOT_SECONDS = 30.0


class TeeLogger:
    """Print to stdout while accumulating lines for results/wrist_structure.txt."""

    def __init__(self) -> None:
        self._buf = io.StringIO()

    def log(self, msg: str = "") -> None:
        print(msg, flush=True)
        self._buf.write(msg + "\n")

    def text(self) -> str:
        return self._buf.getvalue()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_record_files(url: str = ZENODO_API_URL, retries: int = 5) -> list[dict[str, Any]]:
    """Query Zenodo record API with retries and return its file entries."""
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            return resp.json()["files"]
        except Exception as exc:
            if attempt == retries:
                raise
            wait = 3 * attempt
            print(f"API query attempt {attempt} failed ({exc}); retrying in {wait}s...", flush=True)
            time.sleep(wait)
    raise RuntimeError("Unreachable")


def select_smallest_complete_subjects(
    files: list[dict[str, Any]], n_subjects: int = 3
) -> list[tuple[str, dict[str, Any], dict[str, Any], int]]:
    """Return the n_subjects with smallest combined XXX_ECG.mat + XXX_PPG.mat size."""
    by_subject: dict[str, dict[str, dict[str, Any]]] = {}
    for entry in files:
        key = entry["key"]
        if key.endswith("_ECG.mat") or key.endswith("_PPG.mat"):
            sid, kind = key.split("_", 1)
            by_subject.setdefault(sid, {})[kind] = entry

    complete: list[tuple[int, str, dict[str, Any], dict[str, Any]]] = []
    for sid, mapping in by_subject.items():
        if "ECG.mat" in mapping and "PPG.mat" in mapping:
            ecg_info = mapping["ECG.mat"]
            ppg_info = mapping["PPG.mat"]
            total_size = int(ecg_info["size"]) + int(ppg_info["size"])
            complete.append((total_size, sid, ecg_info, ppg_info))

    complete.sort(key=lambda item: item[0])
    return [(sid, ecg_info, ppg_info, total) for total, sid, ecg_info, ppg_info in complete[:n_subjects]]


def download_file_resumable(
    url: str, dest: Path, expected_size: int, expected_md5: str, logger: TeeLogger, max_attempts: int = 120
) -> None:
    """Download a file using HTTP Range resume, retries, and MD5 verification."""
    if dest.exists() and dest.stat().st_size == expected_size:
        existing_md5 = md5_file(dest)
        if existing_md5 == expected_md5:
            logger.log(f"  [OK] {dest.name} already downloaded and MD5 verified ({existing_md5}).")
            return

    t0 = time.time()
    for attempt in range(1, max_attempts + 1):
        current = dest.stat().st_size if dest.exists() else 0
        if current > expected_size:
            dest.unlink()
            current = 0
        if current == expected_size:
            break

        headers = {"Range": f"bytes={current}-"} if current > 0 else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=90) as resp:
                if resp.status_code == 200 and current > 0:
                    current = 0
                    mode = "wb"
                elif resp.status_code in (200, 206):
                    mode = "ab" if current > 0 else "wb"
                else:
                    resp.raise_for_status()
                    mode = "wb"

                with dest.open(mode) as f:
                    last_report = time.time()
                    for chunk in resp.iter_content(chunk_size=512 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        current += len(chunk)
                        now = time.time()
                        if now - last_report >= 15:
                            elapsed = max(now - t0, 1e-6)
                            logger.log(
                                f"    {dest.name}: {current / 1e6:.1f}/{expected_size / 1e6:.1f} MB "
                                f"({current / 1e6 / elapsed:.2f} MB/s)"
                            )
                            last_report = now
        except Exception as exc:
            wait = min(30, 2 * attempt)
            logger.log(
                f"    Attempt {attempt} interrupted at {current / 1e6:.1f} MB ({exc}); retrying in {wait}s..."
            )
            time.sleep(wait)

    actual_size = dest.stat().st_size if dest.exists() else 0
    actual_md5 = md5_file(dest) if dest.exists() else ""
    if actual_size != expected_size or actual_md5 != expected_md5:
        raise RuntimeError(
            f"Verification failed for {dest.name}: size {actual_size}/{expected_size}, md5 {actual_md5}/{expected_md5}"
        )
    dt = time.time() - t0
    logger.log(
        f"  [OK] {dest.name} verified (size={actual_size} B, md5={actual_md5}, {dt:.1f}s)."
    )


def decode_h5_value(h5file: h5py.File, obj: Any) -> Any:
    """Decode a scalar/string/object-reference value from a MATLAB v7.3 HDF5 file."""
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


def log_hdf5_tree(h5file: h5py.File, logger: TeeLogger) -> list[str]:
    """Print every group and dataset in the HDF5 file with shape and dtype."""
    top_keys = [k for k in h5file.keys() if k != "#refs#"]

    def _visitor(name: str, obj: Any) -> None:
        if isinstance(obj, h5py.Group):
            logger.log(f"  [Group]   {name}")
        elif isinstance(obj, h5py.Dataset):
            logger.log(f"  [Dataset] {name} | shape={obj.shape} | dtype={obj.dtype}")

    h5file.visititems(_visitor)
    return top_keys


def collect_numeric_datasets(h5file: h5py.File) -> dict[str, h5py.Dataset]:
    """Return mapping of non-#refs# dataset paths to Dataset objects (resolving 1-cell refs if needed)."""
    datasets: dict[str, h5py.Dataset] = {}

    def _collect(name: str, obj: Any) -> None:
        if name.startswith("#refs#"):
            return
        if isinstance(obj, h5py.Dataset):
            datasets[name] = obj

    h5file.visititems(_collect)
    return datasets


def resolve_array_dataset(h5file: h5py.File, ds: h5py.Dataset) -> np.ndarray | None:
    """Resolve a numeric dataset (or 1-element object reference to a numeric dataset) into a 1D numpy array."""
    if ds.dtype == object and ds.size == 1:
        ref = ds[:].flatten()[0]
        target = h5file[ref]
        if isinstance(target, h5py.Dataset) and np.issubdtype(target.dtype, np.number):
            return np.asarray(target[:]).squeeze()
        return None
    if np.issubdtype(ds.dtype, np.number):
        return np.asarray(ds[:]).squeeze()
    return None


def identify_ecg_datasets(h5file: h5py.File, logger: TeeLogger) -> dict[str, Any]:
    """Identify ECG signal, QRS indices, RR intervals, AF annotations, and clock metadata."""
    datasets = collect_numeric_datasets(h5file)
    names = list(datasets.keys())

    # Signal header rates
    labels: list[str] = []
    rates: dict[str, float] = {}
    if "signalHeader/signal_labels" in h5file and "signalHeader/samples_in_record" in h5file:
        lbl_ds = h5file["signalHeader/signal_labels"]
        rate_ds = h5file["signalHeader/samples_in_record"]
        labels = [str(decode_h5_value(h5file, r)) for r in lbl_ds[:].flatten()]
        rate_vals = [float(np.asarray(decode_h5_value(h5file, r)).flat[0]) for r in rate_ds[:].flatten()]
        rates = dict(zip(labels, rate_vals))

    # Candidate matching by dataset name (prefer largest dataset when multiple match)
    def pick_by_keywords(include: tuple[str, ...], exclude: tuple[str, ...] = ()) -> str | None:
        matches = []
        for nm in names:
            low = nm.lower()
            if "signalheader" in low:
                continue
            if any(ex in low for ex in exclude):
                continue
            if any(inc in low for inc in include):
                matches.append((datasets[nm].size, nm))
        if not matches:
            return None
        matches.sort(reverse=True)
        return matches[0][1]

    ecg_key = pick_by_keywords(("ecg",), exclude=("acc", "header", "time", "day"))
    qrs_key = pick_by_keywords(("qrs", "rpeak", "r_peak"))
    rr_key = pick_by_keywords(("rr",))
    af_key = pick_by_keywords(("af", "annot", "rhythm", "label"))

    # Inspect size/shape/stats of identified datasets
    ecg_ds = datasets[ecg_key] if ecg_key else None
    if ecg_ds is not None and ecg_ds.dtype == object and ecg_ds.size == 1:
        ecg_ds = h5file[ecg_ds[:].flatten()[0]]
    ecg_fs = rates.get(ecg_key or "ECG", 500.0)
    if ecg_key and ecg_key not in rates:
        for lbl, r in rates.items():
            if "ecg" in lbl.lower():
                ecg_fs = r
                break

    ecg_len = int(ecg_ds.size) if ecg_ds is not None else 0
    ecg_nan_count = 0
    if ecg_ds is not None:
        # Chunked NaN count to avoid unnecessary RAM spikes on long recordings
        flat_view = ecg_ds
        if len(flat_view.shape) == 2 and 1 in flat_view.shape:
            chunk = 5_000_000
            axis = int(np.argmax(flat_view.shape))
            for start in range(0, ecg_len, chunk):
                stop = min(start + chunk, ecg_len)
                sl = [slice(None), slice(None)]
                sl[axis] = slice(start, stop)
                ecg_nan_count += int(np.isnan(flat_view[tuple(sl)]).sum())
        else:
            ecg_nan_count = int(np.isnan(flat_view[:]).sum())

    qrs_arr = resolve_array_dataset(h5file, datasets[qrs_key]) if qrs_key else None
    rr_arr = resolve_array_dataset(h5file, datasets[rr_key]) if rr_key else None
    af_raw_ds = datasets[af_key] if af_key else None
    af_arr = resolve_array_dataset(h5file, af_raw_ds) if af_raw_ds is not None else None

    # Infer QRS units (sample indices vs seconds)
    ecg_dur_s = ecg_len / ecg_fs if ecg_fs > 0 else 0.0
    qrs_units = "unknown"
    qrs_sec: np.ndarray | None = None
    if qrs_arr is not None and qrs_arr.size > 0:
        valid_qrs = qrs_arr[~np.isnan(qrs_arr)]
        qmax = float(np.max(valid_qrs)) if valid_qrs.size else 0.0
        if qmax > ecg_dur_s * 1.5:
            qrs_units = f"sample indices (at {ecg_fs:g} Hz; max={qmax:.0f} <= ecg_len={ecg_len})"
            qrs_sec = qrs_arr.astype(np.float64) / ecg_fs
        else:
            qrs_units = f"seconds (max={qmax:.1f} s <= dur={ecg_dur_s:.1f} s)"
            qrs_sec = qrs_arr.astype(np.float64)

    # Infer RR units
    rr_units = "unknown"
    if rr_arr is not None and rr_arr.size > 0:
        valid_rr = rr_arr[~np.isnan(rr_arr)]
        med_rr = float(np.median(valid_rr)) if valid_rr.size else 0.0
        if med_rr > 20.0:
            rr_units = f"milliseconds (median={med_rr:.1f} ms)"
        else:
            rr_units = f"seconds (median={med_rr:.3f} s)"

    # Infer AF annotation format
    af_format = "unknown"
    af_unique: list[Any] = []
    if af_arr is not None:
        valid_af = af_arr[~np.isnan(af_arr)] if np.issubdtype(af_arr.dtype, np.floating) else af_arr
        uniq = np.unique(valid_af)
        af_unique = uniq[:20].tolist()
        if af_arr.ndim == 2 and 2 in af_arr.shape and af_arr.shape != (1, ecg_len) and af_arr.shape != (ecg_len, 1):
            af_format = f"start/end interval pairs shape={af_arr.shape}"
        elif qrs_arr is not None and af_arr.size == qrs_arr.size:
            af_format = f"beat-to-beat labels matching QRS length ({af_arr.size}), unique={af_unique}"
        elif rr_arr is not None and af_arr.size == rr_arr.size:
            af_format = f"beat-to-beat labels matching RR length ({af_arr.size}), unique={af_unique}"
        elif af_arr.size == ecg_len:
            af_format = f"sample-level labels matching ECG length ({af_arr.size}), unique={af_unique}"
        else:
            af_format = f"array shape={af_arr.shape}, size={af_arr.size}, unique(<=20)={af_unique}"
    elif af_raw_ds is not None:
        af_format = f"non-numeric dataset shape={af_raw_ds.shape}, dtype={af_raw_ds.dtype}"

    startday = decode_h5_value(h5file, h5file["recording_startday"]) if "recording_startday" in h5file else None
    starttime = decode_h5_value(h5file, h5file["recording_starttime"]) if "recording_starttime" in h5file else None

    logger.log("  Identified ECG-file datasets:")
    logger.log(f"    signalHeader labels/rates: {rates}")
    logger.log(f"    ECG signal dataset       : {ecg_key} (len={ecg_len}, NaNs={ecg_nan_count}, fs={ecg_fs:g} Hz)")
    logger.log(f"    QRS indices dataset      : {qrs_key} (len={qrs_arr.size if qrs_arr is not None else 0}, units={qrs_units})")
    logger.log(f"    RR intervals dataset     : {rr_key} (len={rr_arr.size if rr_arr is not None else 0}, units={rr_units})")
    logger.log(f"    AF annotations dataset   : {af_key} (format={af_format})")
    logger.log(f"    Clock start              : day={startday!r}, time={starttime!r}")

    return {
        "ecg_key": ecg_key,
        "ecg_fs": ecg_fs,
        "ecg_len": ecg_len,
        "ecg_dur_s": ecg_dur_s,
        "ecg_nan_count": ecg_nan_count,
        "qrs_key": qrs_key,
        "qrs_sec": qrs_sec,
        "rr_key": rr_key,
        "rr_arr": rr_arr,
        "af_key": af_key,
        "af_arr": af_arr,
        "af_format": af_format,
        "startday": startday,
        "starttime": starttime,
    }


def inspect_ppg_segments(h5file: h5py.File, logger: TeeLogger) -> dict[str, Any]:
    """Read PPG segment metadata (sync_method, start times, lengths, sampling rate)."""
    labels: list[str] = []
    rates: dict[str, float] = {}
    if "signalHeader/signal_labels" in h5file and "signalHeader/samples_in_record" in h5file:
        labels = [str(decode_h5_value(h5file, r)) for r in h5file["signalHeader/signal_labels"][:].flatten()]
        rate_vals = [float(np.asarray(decode_h5_value(h5file, r)).flat[0]) for r in h5file["signalHeader/samples_in_record"][:].flatten()]
        rates = dict(zip(labels, rate_vals))

    ppg_fs = rates.get("PPG_GREEN", 100.0)
    n_segs = h5file["PPG_GREEN"].shape[0]
    segments = []
    total_samples = 0

    logger.log(f"  PPG signalHeader rates: {rates}")
    logger.log(f"  PPG segments ({n_segs} total):")
    for idx in range(n_segs):
        day = decode_h5_value(h5file, h5file["recording_startday"][idx, 0])
        tm = decode_h5_value(h5file, h5file["recording_starttime"][idx, 0])
        sync = decode_h5_value(h5file, h5file["sync_method"][idx, 0])
        sig_ds = h5file[h5file["PPG_GREEN"][idx, 0]]
        n_samp = int(sig_ds.size)
        n_nans = int(np.isnan(sig_ds[:]).sum())
        dur_s = n_samp / ppg_fs
        total_samples += n_samp
        seg_info = {
            "seg_idx": idx,
            "startday": day,
            "starttime": tm,
            "sync_method": sync,
            "samples": n_samp,
            "duration_s": dur_s,
            "nan_count": n_nans,
        }
        segments.append(seg_info)
        logger.log(
            f"    seg {idx + 1:2d}: day={day}, time={tm}, sync={sync:<6s}, "
            f"samples={n_samp:8d} ({dur_s / 3600:.2f} h), NaNs={n_nans}"
        )

    return {
        "ppg_fs": ppg_fs,
        "segments": segments,
        "total_ppg_hours": total_samples / ppg_fs / 3600.0,
    }


def parse_clock_seconds(day_val: Any, time_val: Any) -> float:
    """Convert (recording_startday, recording_starttime) on ECG clock to seconds since day 0."""
    day = int(float(str(day_val).strip()))
    parts = str(time_val).strip().split(":")
    h, m, s = float(parts[0]), float(parts[1]), float(parts[2])
    return day * 86400.0 + h * 3600.0 + m * 60.0 + s


def compute_af_stats(ecg_info: dict[str, Any]) -> dict[str, Any]:
    """Compute AF vs non-AF beat counts, seconds (where possible), and AF burden."""
    af_arr = ecg_info["af_arr"]
    rr_arr = ecg_info["rr_arr"]
    qrs_sec = ecg_info["qrs_sec"]
    ecg_dur_s = ecg_info["ecg_dur_s"]

    if af_arr is None:
        return {"af_beats": 0, "non_af_beats": 0, "af_seconds": 0.0, "non_af_seconds": 0.0, "burden_pct": 0.0}

    # Handle interval table (K, 2) or (2, K) vs beat-to-beat array
    if af_arr.ndim == 2 and 2 in af_arr.shape and (qrs_sec is None or af_arr.size != qrs_sec.size):
        pairs = af_arr if af_arr.shape[1] == 2 else af_arr.T
        af_seconds = float(np.nansum(np.maximum(0.0, pairs[:, 1] - pairs[:, 0])))
        if np.nanmax(pairs) > ecg_dur_s * 1.5:
            af_seconds /= ecg_info["ecg_fs"]
        non_af_seconds = max(0.0, ecg_dur_s - af_seconds)
        burden = (100.0 * af_seconds / ecg_dur_s) if ecg_dur_s > 0 else 0.0
        return {
            "af_beats": int(pairs.shape[0]),
            "non_af_beats": 0,
            "af_seconds": af_seconds,
            "non_af_seconds": non_af_seconds,
            "burden_pct": burden,
        }

    flat_af = af_arr.reshape(-1)
    valid = ~np.isnan(flat_af) if np.issubdtype(flat_af.dtype, np.floating) else np.ones(flat_af.size, dtype=bool)
    is_af = np.zeros(flat_af.size, dtype=bool)
    is_af[valid] = flat_af[valid] > 0

    af_beats = int(is_af.sum())
    non_af_beats = int(valid.sum()) - af_beats
    total_valid = af_beats + non_af_beats

    af_seconds = 0.0
    non_af_seconds = 0.0
    if rr_arr is not None and rr_arr.size == flat_af.size:
        rr_s = rr_arr.astype(np.float64).reshape(-1)
        if np.nanmedian(rr_s) > 20.0:
            rr_s = rr_s / 1000.0
        af_seconds = float(np.nansum(rr_s[is_af & valid]))
        non_af_seconds = float(np.nansum(rr_s[(~is_af) & valid]))
        total_s = af_seconds + non_af_seconds
        burden = (100.0 * af_seconds / total_s) if total_s > 0 else (100.0 * af_beats / max(total_valid, 1))
    else:
        burden = (100.0 * af_beats / total_valid) if total_valid > 0 else 0.0

    return {
        "af_beats": af_beats,
        "non_af_beats": non_af_beats,
        "af_seconds": af_seconds,
        "non_af_seconds": non_af_seconds,
        "burden_pct": burden,
    }


def extract_ecg_slice(ds: h5py.Dataset, start: int, stop: int) -> np.ndarray:
    """Read [start:stop] slice from a 1D or (1, N)/(N, 1) HDF5 dataset."""
    if ds.ndim == 1:
        return np.asarray(ds[start:stop], dtype=np.float64)
    axis = int(np.argmax(ds.shape))
    sl = [slice(None), slice(None)]
    sl[axis] = slice(start, stop)
    return np.asarray(ds[tuple(sl)], dtype=np.float64).reshape(-1)


def find_sample_windows(
    ecg_h5: h5py.File,
    ppg_h5: h5py.File,
    ecg_info: dict[str, Any],
    ppg_info: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Find one 30s AF window and one 30s non-AF window overlapping aligned PPG segments."""
    ecg_t0 = parse_clock_seconds(ecg_info["startday"], ecg_info["starttime"])
    ecg_fs = ecg_info["ecg_fs"]
    ppg_fs = ppg_info["ppg_fs"]
    ecg_ds = h5file_ecg_ds = ecg_h5[ecg_info["ecg_key"]]
    if h5file_ecg_ds.dtype == object and h5file_ecg_ds.size == 1:
        ecg_ds = ecg_h5[h5file_ecg_ds[:].flatten()[0]]

    qrs_sec = ecg_info["qrs_sec"]
    af_arr = ecg_info["af_arr"]
    if qrs_sec is None or af_arr is None:
        raise RuntimeError("Missing QRS indices or AF annotations to locate AF/non-AF windows.")

    is_af = af_arr.reshape(-1) > 0
    valid_qrs = ~np.isnan(qrs_sec)
    qrs_sec_v = qrs_sec[valid_qrs]
    is_af_v = is_af[valid_qrs] if is_af.size == qrs_sec.size else is_af

    # Prefer 'beat'-synced PPG segments first, then 'coarse'
    segs_sorted = sorted(ppg_info["segments"], key=lambda s: (0 if str(s["sync_method"]).lower() == "beat" else 1, -s["duration_s"]))

    best_af: dict[str, Any] | None = None
    best_non_af: dict[str, Any] | None = None

    # Scan candidate windows every 15s: strict pass first, relaxed pass fallback
    for af_thresh, non_af_thresh in ((0.95, 0.0), (0.80, 0.05)):
        for seg in segs_sorted:
            seg_t0 = parse_clock_seconds(seg["startday"], seg["starttime"])
            seg_rel_start = seg_t0 - ecg_t0
            seg_rel_end = seg_rel_start + seg["duration_s"]
            win_start_min = max(0.0, seg_rel_start)
            win_start_max = min(ecg_info["ecg_dur_s"], seg_rel_end) - PLOT_SECONDS
            if win_start_max <= win_start_min:
                continue

            ppg_ds = ppg_h5[ppg_h5["PPG_GREEN"][seg["seg_idx"], 0]]

            for w_start in np.arange(win_start_min, win_start_max, 15.0):
                i0 = int(np.searchsorted(qrs_sec_v, w_start))
                i1 = int(np.searchsorted(qrs_sec_v, w_start + PLOT_SECONDS))
                if i1 - i0 < 12:
                    continue

                af_frac = float(np.mean(is_af_v[i0:i1]))
                need_af = af_frac >= af_thresh and best_af is None
                need_non_af = af_frac <= non_af_thresh and best_non_af is None
                if not (need_af or need_non_af):
                    continue

                e0 = int(round(w_start * ecg_fs))
                e1 = e0 + int(round(PLOT_SECONDS * ecg_fs))
                p0 = int(round((w_start - seg_rel_start) * ppg_fs))
                p1 = p0 + int(round(PLOT_SECONDS * ppg_fs))
                if e0 < 0 or e1 > ecg_info["ecg_len"] or p0 < 0 or p1 > seg["samples"]:
                    continue

                ecg_win = extract_ecg_slice(ecg_ds, e0, e1)
                ppg_win = extract_ecg_slice(ppg_ds, p0, p1)
                if np.isnan(ecg_win).mean() > 0.02 or np.isnan(ppg_win).mean() > 0.02:
                    continue
                if np.nanstd(ecg_win) < 1e-6 or np.nanstd(ppg_win) < 1e-6:
                    continue

                payload = {
                    "label": "AF" if af_frac >= af_thresh else "non-AF",
                    "w_start_s": float(w_start),
                    "seg_idx": seg["seg_idx"] + 1,
                    "sync_method": seg["sync_method"],
                    "startday": seg["startday"],
                    "starttime": seg["starttime"],
                    "seg_offset_s": float(w_start - seg_rel_start),
                    "af_frac": af_frac,
                    "ecg": ecg_win,
                    "ppg": ppg_win,
                    "ecg_fs": ecg_fs,
                    "ppg_fs": ppg_fs,
                }
                if need_af:
                    best_af = payload
                elif need_non_af:
                    best_non_af = payload

                if best_af is not None and best_non_af is not None:
                    return best_af, best_non_af

    if best_af is None or best_non_af is None:
        raise RuntimeError(
            f"Could not find both AF ({best_af is not None}) and non-AF ({best_non_af is not None}) "
            "30s clean overlapping windows."
        )
    return best_af, best_non_af


def plot_wrist_samples(subject_id: str, af_win: dict[str, Any], non_af_win: dict[str, Any], out_path: Path) -> None:
    """Save 30s stacked ECG and PPG on a shared time axis for AF and non-AF periods."""
    fig = plt.figure(figsize=(14, 7), constrained_layout=True)
    outer = gridspec.GridSpec(1, 2, figure=fig, wspace=0.18)

    for col, win in enumerate((af_win, non_af_win)):
        inner = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, col], hspace=0.12)
        t_ecg = np.arange(len(win["ecg"])) / win["ecg_fs"]
        t_ppg = np.arange(len(win["ppg"])) / win["ppg_fs"]

        ax_ecg = fig.add_subplot(inner[0, 0])
        ax_ppg = fig.add_subplot(inner[1, 0], sharex=ax_ecg)

        ax_ecg.plot(t_ecg, win["ecg"], color="#1f77b4", linewidth=0.7)
        ax_ecg.set_ylabel("ECG")
        ax_ecg.set_title(
            f"Subject {subject_id} — {win['label']} "
            f"(PPG seg {win['seg_idx']}, sync={win['sync_method']}, "
            f"t_ecg={win['w_start_s']:.0f}s)",
            fontsize=10.5,
            fontweight="bold",
        )
        ax_ecg.grid(True, alpha=0.25)
        plt.setp(ax_ecg.get_xticklabels(), visible=False)

        ax_ppg.plot(t_ppg, win["ppg"], color="#d62728", linewidth=0.8)
        ax_ppg.set_ylabel("PPG (green)")
        ax_ppg.set_xlabel("Time (s, aligned to ECG clock)")
        ax_ppg.set_xlim(0, PLOT_SECONDS)
        ax_ppg.grid(True, alpha=0.25)

    fig.suptitle(
        f"Zenodo 23921320 Subject {subject_id}: 30s Synchronised ECG & Wrist PPG (AF vs non-AF)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def resolve_results_dir() -> Path:
    here = Path(__file__).resolve()
    if here.parent.name == "src":
        return here.parent.parent / "results"
    return Path("results")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & inspect 3 smallest complete Zenodo 23921320 subjects.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="Target directory for .mat files.")
    args = parser.parse_args()

    logger = TeeLogger()
    results_dir = resolve_results_dir()
    results_dir.mkdir(parents=True, exist_ok=True)
    args.raw_dir.mkdir(parents=True, exist_ok=True)

    logger.log(f"1. Querying {ZENODO_API_URL} ...")
    files = fetch_record_files(ZENODO_API_URL)
    logger.log(f"   Found {len(files)} files in Zenodo record 23921320.")

    selected = select_smallest_complete_subjects(files, n_subjects=3)
    logger.log("2. Three smallest complete (ECG + PPG) subjects:")
    for sid, ecg_info, ppg_info, total in selected:
        logger.log(
            f"   Subject {sid}: total={total / 1e6:.2f} MB "
            f"({ecg_info['key']}={ecg_info['size'] / 1e6:.2f} MB, "
            f"{ppg_info['key']}={ppg_info['size'] / 1e6:.2f} MB)"
        )

    logger.log(f"\nDownloading 6 files to {args.raw_dir} ...")
    for sid, ecg_info, ppg_info, _ in selected:
        for info in (ecg_info, ppg_info):
            download_file_resumable(
                info["links"]["self"],
                args.raw_dir / info["key"],
                int(info["size"]),
                info["checksum"].split(":", 1)[1],
                logger,
            )

    subject_summaries: list[dict[str, Any]] = []
    for sid, ecg_info_meta, ppg_info_meta, _ in selected:
        ecg_path = args.raw_dir / ecg_info_meta["key"]
        ppg_path = args.raw_dir / ppg_info_meta["key"]

        logger.log(f"\n================ Subject {sid} ================")
        logger.log(f"3. ECG HDF5 Tree ({ecg_path.name}):")
        with h5py.File(ecg_path, "r") as ecg_h5:
            log_hdf5_tree(ecg_h5, logger)
            ecg_parsed = identify_ecg_datasets(ecg_h5, logger)

        logger.log(f"\n4. PPG HDF5 Tree & Segments ({ppg_path.name}):")
        with h5py.File(ppg_path, "r") as ppg_h5:
            log_hdf5_tree(ppg_h5, logger)
            ppg_parsed = inspect_ppg_segments(ppg_h5, logger)

        af_stats = compute_af_stats(ecg_parsed)
        ecg_hours = ecg_parsed["ecg_dur_s"] / 3600.0
        ecg_valid_hours = (ecg_parsed["ecg_len"] - ecg_parsed["ecg_nan_count"]) / ecg_parsed["ecg_fs"] / 3600.0
        logger.log(f"\n5. Subject {sid} Summary:")
        logger.log(f"   ECG duration : {ecg_hours:.2f} h (non-NaN: {ecg_valid_hours:.2f} h)")
        logger.log(f"   PPG duration : {ppg_parsed['total_ppg_hours']:.2f} h across {len(ppg_parsed['segments'])} segments")
        logger.log(
            f"   AF vs non-AF : {af_stats['af_beats']} AF beats ({af_stats['af_seconds'] / 3600:.2f} h) vs "
            f"{af_stats['non_af_beats']} non-AF beats ({af_stats['non_af_seconds'] / 3600:.2f} h)"
        )
        logger.log(f"   AF burden    : {af_stats['burden_pct']:.2f}%")

        subject_summaries.append(
            {
                "sid": sid,
                "ecg_path": ecg_path,
                "ppg_path": ppg_path,
                "ecg_parsed": ecg_parsed,
                "ppg_parsed": ppg_parsed,
                "af_stats": af_stats,
            }
        )

    # Pick subject with most AF (by AF seconds, then AF beats)
    top_subj = max(subject_summaries, key=lambda s: (s["af_stats"]["af_seconds"], s["af_stats"]["af_beats"]))
    logger.log(
        f"\n6. Plotting 30s AF & non-AF windows for subject {top_subj['sid']} "
        f"(AF burden={top_subj['af_stats']['burden_pct']:.2f}%)..."
    )

    plot_path = results_dir / "wrist_samples.png"
    with h5py.File(top_subj["ecg_path"], "r") as ecg_h5, h5py.File(top_subj["ppg_path"], "r") as ppg_h5:
        af_win, non_af_win = find_sample_windows(ecg_h5, ppg_h5, top_subj["ecg_parsed"], top_subj["ppg_parsed"])
        plot_wrist_samples(top_subj["sid"], af_win, non_af_win, plot_path)

    logger.log(
        f"   AF window    : seg {af_win['seg_idx']} (sync={af_win['sync_method']}), "
        f"t_ecg={af_win['w_start_s']:.1f}s"
    )
    logger.log(
        f"   non-AF window: seg {non_af_win['seg_idx']} (sync={non_af_win['sync_method']}), "
        f"t_ecg={non_af_win['w_start_s']:.1f}s"
    )
    logger.log(f"   Saved plot to {plot_path}")

    summary_path = results_dir / "wrist_structure.txt"
    logger.log(f"\n7. Saving text summary to {summary_path}")
    summary_path.write_text(logger.text(), encoding="utf-8")


if __name__ == "__main__":
    main()
