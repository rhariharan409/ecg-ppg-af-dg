"""Inspect the Zenodo 11242869 / 23921320 wrist PPG + ECG AF dataset metadata and local files."""

from pathlib import Path

import numpy as np
import pandas as pd

try:
    import h5py
except ImportError:
    h5py = None

DATA_DIR = Path("data/raw/wrist_af")
RESULTS_DIR = Path("results")

# Metadata observed from Zenodo API record 11242869 -> latest record 23921320
ZENODO_METADATA = {
    "requested_record_id": 11242869,
    "latest_record_id": 23921320,
    "title": (
        "Long-term electrocardiogram and wrist-based photoplethysmogram recordings "
        "with annotated atrial fibrillation episodes"
    ),
    "license": "CC BY-NC-SA 4.0 (other-nc)",
    "total_files": 76,
    "total_size_gb": 62.71,
    "ecg_file_count": 39,
    "ppg_file_count": 35,
    "subjects_missing_ppg": ["024", "025", "034", "037"],
    "stated_patients": 39,
    "stated_total_days": 261,
    "stated_ecg_fs_hz": 500,
    "stated_ecg_acc_fs_hz": 25,
    "stated_ppg_fs_hz": 100,
    "stated_ppg_acc_fs_hz": 50,
}


def decode_h5_str(h5file: "h5py.File", ref: object) -> str:
    """Decode a MATLAB v7.3 uint16 string dataset reference."""
    ds = h5file[ref]
    if ds.dtype == np.uint16:
        return "".join(chr(int(c)) for c in ds[:].flatten())
    return str(ds[:].flatten().tolist())


def inspect_ppg_mat(mat_path: Path) -> dict:
    """Inspect a MATLAB v7.3 XXX_PPG.mat file via h5py."""
    if h5py is None:
        raise ImportError("h5py is required to read MATLAB v7.3 (.mat) files.")

    with h5py.File(mat_path, "r") as f:
        labels = [decode_h5_str(f, ref[0]) for ref in f["signalHeader/signal_labels"]]
        rates = [float(f[ref[0]][:].flat[0]) for ref in f["signalHeader/samples_in_record"]]
        n_segs = f["PPG_GREEN"].shape[0]
        segments = []
        total_samples = 0
        total_nans = 0
        ppg_fs = rates[labels.index("PPG_GREEN")] if "PPG_GREEN" in labels else 100.0

        for idx in range(n_segs):
            sig = f[f["PPG_GREEN"][idx, 0]][:]
            n_samples = int(sig.size)
            n_nans = int(np.isnan(sig).sum())
            total_samples += n_samples
            total_nans += n_nans
            segments.append(
                {
                    "segment": idx + 1,
                    "startday": decode_h5_str(f, f["recording_startday"][idx, 0]),
                    "starttime": decode_h5_str(f, f["recording_starttime"][idx, 0]),
                    "sync_method": decode_h5_str(f, f["sync_method"][idx, 0]),
                    "samples": n_samples,
                    "duration_s": round(n_samples / ppg_fs, 2),
                    "nan_count": n_nans,
                }
            )

    return {
        "file": mat_path.name,
        "format": "MATLAB v7.3 (HDF5)",
        "labels": labels,
        "rates_hz": dict(zip(labels, rates)),
        "segments": segments,
        "total_duration_h": round(total_samples / ppg_fs / 3600.0, 3),
        "total_nans": total_nans,
    }


def inspect_subject_info(xlsx_path: Path) -> pd.DataFrame:
    """Load subject_info.xlsx (skipping the sub-header row 0)."""
    df = pd.read_excel(xlsx_path, sheet_name="Sheet1")
    df = df[df["Patient ID"].notna()].copy()
    df["Patient ID"] = df["Patient ID"].astype(int)
    return df


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / DATA_DIR
    results_dir = project_root / RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=== Wrist AF Dataset Inspection (Zenodo 11242869 -> Latest 23921320) ===")
    print(f"Title: {ZENODO_METADATA['title']}")
    print(f"License: {ZENODO_METADATA['license']}")
    print(
        f"Patients in description: {ZENODO_METADATA['stated_patients']} "
        f"(PPG files available: {ZENODO_METADATA['ppg_file_count']}; "
        f"missing PPG for subjects {', '.join(ZENODO_METADATA['subjects_missing_ppg'])})"
    )
    print(
        f"Sampling rates (stated): ECG = {ZENODO_METADATA['stated_ecg_fs_hz']} Hz "
        f"(chest acc = {ZENODO_METADATA['stated_ecg_acc_fs_hz']} Hz), "
        f"PPG = {ZENODO_METADATA['stated_ppg_fs_hz']} Hz "
        f"(wrist acc = {ZENODO_METADATA['stated_ppg_acc_fs_hz']} Hz)"
    )
    print(
        "File format: MATLAB v7.3 (.mat, HDF5) per-patient files (XXX_ECG.mat, XXX_PPG.mat) "
        "+ subject_info.xlsx"
    )
    print(
        "AF annotations: Beat-to-beat AF labels stored inside XXX_ECG.mat alongside QRS indices "
        "and RR intervals (exact array/column names require downloading an XXX_ECG.mat file; "
        "smallest 006_ECG.mat is 605.6 MB)."
    )
    print(
        "Timestamp alignment: PPG & wrist accelerometer are aligned to the ECG clock via "
        "recording_startday + recording_starttime; each PPG segment carries sync_method "
        "('beat' ~ +-0.05 s assuming 0.3 s pulse delay, or 'coarse' ~ +-1 s)."
    )

    xlsx_path = data_dir / "subject_info.xlsx"
    if xlsx_path.exists():
        df_info = inspect_subject_info(xlsx_path)
        gender_col = [c for c in df_info.columns if str(c).startswith("Gender")][0]
        n_female = int((df_info[gender_col] == 1).sum())
        n_male = int((df_info[gender_col] == 0).sum())
        print(
            f"\nsubject_info.xlsx: {len(df_info)} patients "
            f"(male={n_male}, female={n_female}, "
            f"age={df_info['Age, years'].min():.0f}-{df_info['Age, years'].max():.0f} yrs)"
        )
        print("AF burden in subject_info.xlsx: not reported (no AF burden or episode count column).")

    ppg_files = sorted(data_dir.glob("*_PPG.mat"))
    ecg_files = sorted(data_dir.glob("*_ECG.mat"))

    for ppg_path in ppg_files:
        info = inspect_ppg_mat(ppg_path)
        print(f"\nLocal PPG file inspected: {info['file']} ({info['format']})")
        print(f"  Channels & rates (Hz): {info['rates_hz']}")
        print(f"  Total PPG duration: {info['total_duration_h']} h, total PPG_GREEN NaNs: {info['total_nans']}")
        print(pd.DataFrame(info["segments"]).to_string(index=False))

    if not ecg_files:
        print(
            "\nNote: No *_ECG.mat file is downloaded locally (stopped per user instruction due to "
            "605.6 MB smallest ECG file size at 0.11 MB/s), so results/wrist_samples.png was not generated."
        )

    print("\n=== Summary ===")
    print(
        f"- Patient count: {ZENODO_METADATA['stated_patients']} total "
        f"(matches 39; FLAG: only {ZENODO_METADATA['ppg_file_count']} have usable PPG — "
        f"subjects {', '.join(ZENODO_METADATA['subjects_missing_ppg'])} are ECG-only)."
    )
    print(
        f"- Total hours: {ZENODO_METADATA['stated_total_days']} monitoring days stated "
        f"(~{ZENODO_METADATA['stated_total_days'] * 24:,} h total ECG target; "
        "exact usable paired PPG hours are lower due to charging/dropout gaps)."
    )
    print("- Estimated AF burden: unavailable without downloading XXX_ECG.mat beat-to-beat annotations.")
    print(
        "- Paired ECG-PPG windowing challenges:\n"
        "  1. Different sampling rates (ECG 500 Hz vs PPG 100 Hz) require resampling.\n"
        "  2. Four subjects (024, 025, 034, 037) have no PPG; remaining PPGs are split into "
        "discontinuous segments with gaps.\n"
        "  3. Sync accuracy varies by segment ('beat' +-0.05 s vs 'coarse' +-1 s) and assumes "
        "a fixed 0.3 s pulse delay.\n"
        "  4. Heavy daytime motion artifacts in wrist PPG, NaN-filled lost packets, and slight "
        "clock/sampling-rate drift.\n"
        "  5. Large storage/transfer size (62.71 GB total; 370.9 MB to 1.68 GB per ECG file; "
        "MATLAB v7.3 HDF5 requires h5py)."
    )


if __name__ == "__main__":
    main()
