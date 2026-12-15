"""Inspect the MIMIC PERform AF WFDB dataset, save a summary CSV, and plot sample traces."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wfdb

DATA_DIR = Path("data/raw/perform_af")
RESULTS_DIR = Path("results")
PLOT_SECONDS = 30


def find_channel_index(sig_names: list[str], keyword: str) -> int | None:
    """Return the first channel index whose name contains keyword (case-insensitive)."""
    kw = keyword.lower()
    for idx, name in enumerate(sig_names):
        if kw in name.lower():
            return idx
    return None


def infer_group(hea_path: Path) -> str:
    """Infer subject group ('AF' or 'non-AF') from path/filename."""
    text = str(hea_path).lower()
    if "non_af" in text:
        return "non-AF"
    return "AF"


def short_channel_names(sig_names: list[str]) -> str:
    """Extract concise channel names from WFDB signal description strings."""
    return ", ".join(name.split(",")[0].strip() for name in sig_names)


def load_subject(hea_path: Path) -> tuple[dict, np.ndarray, np.ndarray, float]:
    """Load a single WFDB record and extract summary metadata plus ECG/PPG signals."""
    record = wfdb.read_record(str(hea_path.with_suffix("")), layout="uniform")

    sig_names = [ch.logical.name for ch in record.metadata.channels]
    ecg_idx = find_channel_index(sig_names, "ecg")
    ppg_idx = find_channel_index(sig_names, "ppg")
    if ecg_idx is None or ppg_idx is None:
        raise ValueError(f"Missing ECG or PPG channel in {hea_path.name}: {sig_names}")

    signals = record.signals.values
    ecg = signals[:, ecg_idx]
    ppg = signals[:, ppg_idx]
    fs = float(record.metadata.fs)
    n_frames = int(record.metadata.n_frames)

    row = {
        "subject_id": hea_path.stem,
        "group": infer_group(hea_path),
        "sampling_rate_hz": fs,
        "duration_s": round(float(n_frames) / fs, 3),
        "channel_names": short_channel_names(sig_names),
        "ecg_nan_count": int(np.isnan(ecg).sum()),
        "ppg_nan_count": int(np.isnan(ppg).sum()),
    }
    return row, ecg, ppg, fs


def plot_samples(samples: list[dict], out_path: Path) -> None:
    """Plot the first 30s of ECG and PPG stacked on a shared time axis for 2 AF and 2 non-AF subjects."""
    fig = plt.figure(figsize=(14, 9), constrained_layout=True)
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.28, wspace=0.18)

    for idx, item in enumerate(samples):
        row, col = divmod(idx, 2)
        inner = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=outer[row, col], hspace=0.12
        )

        fs = item["fs"]
        n_samples = min(int(PLOT_SECONDS * fs), len(item["ecg"]), len(item["ppg"]))
        t = np.arange(n_samples) / fs

        ax_ecg = fig.add_subplot(inner[0, 0])
        ax_ppg = fig.add_subplot(inner[1, 0], sharex=ax_ecg)

        ax_ecg.plot(t, item["ecg"][:n_samples], color="#1f77b4", linewidth=0.8)
        ax_ecg.set_ylabel("ECG (mV)")
        ax_ecg.set_title(f"{item['subject_id']} ({item['group']})", fontsize=11, fontweight="bold")
        ax_ecg.grid(True, alpha=0.25)
        plt.setp(ax_ecg.get_xticklabels(), visible=False)

        ax_ppg.plot(t, item["ppg"][:n_samples], color="#d62728", linewidth=0.8)
        ax_ppg.set_ylabel("PPG (NU)")
        ax_ppg.set_xlabel("Time (s)")
        ax_ppg.set_xlim(0, PLOT_SECONDS)
        ax_ppg.grid(True, alpha=0.25)

    fig.suptitle(
        f"MIMIC PERform AF: First {PLOT_SECONDS}s of Synchronised ECG and PPG",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / DATA_DIR
    results_dir = project_root / RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)

    hea_files = sorted(data_dir.rglob("*.hea"))
    if not hea_files:
        raise FileNotFoundError(f"No WFDB .hea files found under {data_dir}")

    rows: list[dict] = []
    af_samples: list[dict] = []
    non_af_samples: list[dict] = []

    for hea_path in hea_files:
        row, ecg, ppg, fs = load_subject(hea_path)
        rows.append(row)
        if row["group"] == "AF" and len(af_samples) < 2:
            af_samples.append({"subject_id": row["subject_id"], "group": row["group"], "ecg": ecg, "ppg": ppg, "fs": fs})
        elif row["group"] == "non-AF" and len(non_af_samples) < 2:
            non_af_samples.append({"subject_id": row["subject_id"], "group": row["group"], "ecg": ecg, "ppg": ppg, "fs": fs})

    df = pd.DataFrame(rows)
    df = df.sort_values(["group", "subject_id"]).reset_index(drop=True)

    print(df.to_string(index=False))
    print(
        f"\nSummary: {len(df)} subjects total "
        f"({(df['group'] == 'AF').sum()} AF, {(df['group'] == 'non-AF').sum()} non-AF)"
    )

    csv_path = results_dir / "perform_af_summary.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved summary CSV to {csv_path}")

    plot_path = results_dir / "perform_af_samples.png"
    plot_samples(af_samples + non_af_samples, plot_path)
    print(f"Saved sample plot to {plot_path}")


if __name__ == "__main__":
    main()
