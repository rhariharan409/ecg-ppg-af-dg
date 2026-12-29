"""5-fold subject-grouped CV training for ecg, ppg, fusion, and fusion_aug."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import random

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model import MultimodalAFNet

SEED = 42
FS = 100
EPOCHS = 30
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
EXPERIMENTS = ("ecg", "ppg", "fusion", "fusion_aug")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def shift_signal_batch(x: torch.Tensor, shifts: np.ndarray) -> torch.Tensor:
    """Shift each 1D signal in batch by shifts[i] samples with zero padding (no wrap-around)."""
    out = torch.zeros_like(x)
    length = x.shape[1]
    for i, s in enumerate(shifts):
        s_int = int(s)
        if s_int == 0:
            out[i] = x[i]
        elif s_int > 0:
            out[i, s_int:] = x[i, : length - s_int]
        else:
            out[i, : length + s_int] = x[i, -s_int:]
    return out


def augment_multimodal_batch(
    ecg: torch.Tensor,
    ppg: torch.Tensor,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply training-only augmentations: noise, baseline wander, scaling, <=1s shift, modality drop."""
    bsz, length = ecg.shape
    device = ecg.device
    ecg_aug = ecg.clone()
    ppg_aug = ppg.clone()
    t = torch.arange(length, device=device, dtype=ecg.dtype) / float(FS)

    for sig in (ecg_aug, ppg_aug):
        # 1. Additive Gaussian noise
        noise_mask = torch.from_numpy((rng.random(bsz) < 0.7).astype(np.float32)).to(device).unsqueeze(1)
        noise_std = torch.from_numpy(rng.uniform(0.02, 0.15, size=(bsz, 1)).astype(np.float32)).to(device)
        sig.add_(noise_mask * noise_std * torch.randn_like(sig))

        # 2. Low-frequency baseline wander (0.05 - 0.40 Hz)
        wander_mask = torch.from_numpy((rng.random(bsz) < 0.7).astype(np.float32)).to(device).unsqueeze(1)
        freqs = torch.from_numpy(rng.uniform(0.05, 0.40, size=(bsz, 1)).astype(np.float32)).to(device)
        amps = torch.from_numpy(rng.uniform(0.05, 0.25, size=(bsz, 1)).astype(np.float32)).to(device)
        phases = torch.from_numpy(rng.uniform(0.0, 2.0 * np.pi, size=(bsz, 1)).astype(np.float32)).to(device)
        sig.add_(wander_mask * amps * torch.sin(2.0 * np.pi * freqs * t.unsqueeze(0) + phases))

        # 3. Amplitude scaling (0.7 - 1.3)
        scale_mask = rng.random(bsz) < 0.7
        scales = np.ones((bsz, 1), dtype=np.float32)
        scales[scale_mask, 0] = rng.uniform(0.7, 1.3, size=int(scale_mask.sum())).astype(np.float32)
        sig.mul_(torch.from_numpy(scales).to(device))

    # 4. Relative time shift between ECG and PPG up to +/- 1 s (+/- 100 samples at 100 Hz)
    shift_mask = rng.random(bsz) < 0.7
    shifts = np.zeros(bsz, dtype=np.int64)
    shifts[shift_mask] = rng.integers(-FS, FS + 1, size=int(shift_mask.sum()))
    ppg_aug = shift_signal_batch(ppg_aug, shifts)

    # 5. Random dropping of one signal (never both)
    drop_probs = rng.random(bsz)
    drop_ecg = drop_probs < 0.125
    drop_ppg = (drop_probs >= 0.125) & (drop_probs < 0.25)
    if np.any(drop_ecg):
        ecg_aug[torch.from_numpy(drop_ecg).to(device)] = 0.0
    if np.any(drop_ppg):
        ppg_aug[torch.from_numpy(drop_ppg).to(device)] = 0.0

    return ecg_aug, ppg_aug


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(np.int64)
    return {
        "sensitivity": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "specificity": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
    }


@torch.no_grad()
def predict_probs(model: MultimodalAFNet, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, ys = [], []
    for ecg_b, ppg_b, y_b in loader:
        ecg_b = ecg_b.to(device)
        ppg_b = ppg_b.to(device)
        logits = model(ecg=ecg_b, ppg=ppg_b)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(y_b.numpy())
    return np.concatenate(ys), np.concatenate(probs)


def run_fold(
    exp_name: str,
    fold: int,
    ecg: np.ndarray,
    ppg: np.ndarray,
    labels: np.ndarray,
    subjects: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    ckpt_dir: Path,
    device: torch.device,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Train one CV fold with nested subject-grouped validation for checkpoint selection."""
    # Verify zero subject leakage across outer train/test
    train_subjs = set(subjects[train_idx].tolist())
    test_subjs = set(subjects[test_idx].tolist())
    assert train_subjs.isdisjoint(test_subjs), f"Subject leakage in fold {fold}!"

    # Nested split of outer training subjects into inner train + inner val for model selection
    inner_cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED + fold)
    rel_tr, rel_val = next(inner_cv.split(train_idx, labels[train_idx], groups=subjects[train_idx]))
    inner_tr_idx = train_idx[rel_tr]
    inner_val_idx = train_idx[rel_val]
    assert set(subjects[inner_tr_idx]).isdisjoint(set(subjects[inner_val_idx]))

    tr_ds = TensorDataset(
        torch.from_numpy(ecg[inner_tr_idx]),
        torch.from_numpy(ppg[inner_tr_idx]),
        torch.from_numpy(labels[inner_tr_idx].astype(np.float32)),
    )
    val_ds = TensorDataset(
        torch.from_numpy(ecg[inner_val_idx]),
        torch.from_numpy(ppg[inner_val_idx]),
        torch.from_numpy(labels[inner_val_idx].astype(np.float32)),
    )
    te_ds = TensorDataset(
        torch.from_numpy(ecg[test_idx]),
        torch.from_numpy(ppg[test_idx]),
        torch.from_numpy(labels[test_idx].astype(np.float32)),
    )

    gen = torch.Generator().manual_seed(SEED + fold)
    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=BATCH_SIZE, shuffle=False)

    model_mode = "fusion" if exp_name == "fusion_aug" else exp_name
    set_seed(SEED + fold)
    model = MultimodalAFNet(mode=model_mode).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.BCEWithLogitsLoss()
    aug_rng = np.random.default_rng(SEED * 100 + fold)

    best_score = (-1.0, float("-inf"))  # (val_auroc, -val_loss)
    ckpt_path = ckpt_dir / f"{exp_name}_fold{fold}.pt"

    for _epoch in range(EPOCHS):
        model.train()
        for ecg_b, ppg_b, y_b in tr_loader:
            ecg_b = ecg_b.to(device)
            ppg_b = ppg_b.to(device)
            y_b = y_b.to(device)

            if exp_name == "fusion_aug":
                ecg_b, ppg_b = augment_multimodal_batch(ecg_b, ppg_b, aug_rng)

            optimizer.zero_grad()
            logits = model(ecg=ecg_b, ppg=ppg_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()

        scheduler.step()

        # Inner validation checkpointing
        val_y, val_prob = predict_probs(model, val_loader, device)
        val_eps = np.clip(val_prob, 1e-6, 1.0 - 1e-6)
        val_loss = float(-np.mean(val_y * np.log(val_eps) + (1.0 - val_y) * np.log(1.0 - val_eps)))
        val_auroc = float(roc_auc_score(val_y, val_prob)) if len(np.unique(val_y)) > 1 else 0.5
        score = (val_auroc, -val_loss)
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "experiment": exp_name,
                    "mode": model_mode,
                    "fold": fold,
                    "model_state_dict": model.state_dict(),
                    "val_auroc": val_auroc,
                    "val_loss": val_loss,
                    "test_subjects": sorted(test_subjs),
                },
                ckpt_path,
            )

    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    test_y, test_prob = predict_probs(model, te_loader, device)
    metrics = compute_metrics(test_y.astype(np.int64), test_prob)
    return metrics, test_y.astype(np.int64), test_prob


def append_results_md(results_md: Path, rows: list[dict[str, str]]) -> None:
    """Append experiment summary rows to the Experiment log table in RESULTS.md."""
    existing = results_md.read_text(encoding="utf-8")
    if not existing.endswith("\n"):
        existing += "\n"
    lines = []
    for r in rows:
        lines.append(
            f"| {r['date']} | {r['model']} | {r['settings']} | "
            f"{r['sensitivity']} | {r['specificity']} | {r['f1']} | "
            f"{r['auroc']} | {r['auprc']} | {r['notes']} |"
        )
    results_md.write_text(existing + "\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data/processed/perform.npz"
    ckpt_dir = project_root / "checkpoints"
    results_md = project_root / "RESULTS.md"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | SEED={SEED}")

    data = np.load(data_path, allow_pickle=False)
    ecg = data["ecg"].astype(np.float32)
    ppg = data["ppg"].astype(np.float32)
    labels = data["label"].astype(np.int64)
    subjects = data["subject_id"].astype(str)

    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(outer_cv.split(ecg, labels, groups=subjects))

    print("\n5-Fold Subject-Grouped Splits:")
    for fold_idx, (tr_i, te_i) in enumerate(splits, start=1):
        te_subjs = sorted(set(subjects[te_i].tolist()))
        n_af_s = len({s for s, y in zip(subjects[te_i], labels[te_i]) if y == 1})
        n_non_s = len(te_subjs) - n_af_s
        print(
            f"  Fold {fold_idx}: train={len(tr_i)} wins ({len(set(subjects[tr_i]))} subjs) | "
            f"test={len(te_i)} wins ({len(te_subjs)} subjs: {n_af_s} AF, {n_non_s} non-AF)"
        )

    summary_rows: list[dict[str, str]] = []
    today = date.today().isoformat()

    for exp_name in EXPERIMENTS:
        print(f"\n=== Running {exp_name} ===")
        fold_metrics: list[dict[str, float]] = []
        subj_probs: dict[str, list[float]] = {}
        subj_true: dict[str, int] = {}

        for fold_idx, (tr_i, te_i) in enumerate(splits, start=1):
            metrics, te_y, te_prob = run_fold(
                exp_name, fold_idx, ecg, ppg, labels, subjects, tr_i, te_i, ckpt_dir, device
            )
            fold_metrics.append(metrics)
            for s, y_val, p_val in zip(subjects[te_i], te_y, te_prob):
                subj_probs.setdefault(str(s), []).append(float(p_val))
                subj_true[str(s)] = int(y_val)

            print(
                f"  Fold {fold_idx}: Sens={metrics['sensitivity']:.4f}, "
                f"Spec={metrics['specificity']:.4f}, F1={metrics['f1']:.4f}, "
                f"AUROC={metrics['auroc']:.4f}, AUPRC={metrics['auprc']:.4f}"
            )

        # Subject-level aggregated metrics (mean window probability per subject)
        s_y = np.array([subj_true[s] for s in sorted(subj_true)])
        s_p = np.array([float(np.mean(subj_probs[s])) for s in sorted(subj_true)])
        subj_metrics = compute_metrics(s_y, s_p)
        print(
            f"  Subject-level (pooled OOF mean prob): "
            f"Sens={subj_metrics['sensitivity']:.4f}, Spec={subj_metrics['specificity']:.4f}, "
            f"F1={subj_metrics['f1']:.4f}, AUROC={subj_metrics['auroc']:.4f}, AUPRC={subj_metrics['auprc']:.4f}"
        )

        agg: dict[str, str] = {}
        for k in ("sensitivity", "specificity", "f1", "auroc", "auprc"):
            vals = np.array([m[k] for m in fold_metrics], dtype=np.float64)
            agg[k] = f"{vals.mean():.4f} ± {vals.std(ddof=1):.4f}"

        settings = (
            "5-fold StratifiedGroupKFold (subject), 30ep, AdamW lr=1e-3, BS=32, seed=42"
            + ("; aug: noise+wander+scale+<=1s shift+drop" if exp_name == "fusion_aug" else "")
        )
        summary_rows.append(
            {
                "date": today,
                "model": f"1D-CNN ({exp_name})",
                "settings": settings,
                "sensitivity": agg["sensitivity"],
                "specificity": agg["specificity"],
                "f1": agg["f1"],
                "auroc": agg["auroc"],
                "auprc": agg["auprc"],
                "notes": f"MIMIC PERform AF (35 subjs, 1399 wins); Subj AUROC={subj_metrics['auroc']:.4f}",
            }
        )

    print("\n=== Final 5-Fold Cross-Validation Results (Mean ± Std) ===")
    header = f"{'Experiment':<12} | {'Sensitivity':<16} | {'Specificity':<16} | {'F1':<16} | {'AUROC':<16} | {'AUPRC':<16}"
    print(header)
    print("-" * len(header))
    for exp_name, r in zip(EXPERIMENTS, summary_rows):
        print(
            f"{exp_name:<12} | {r['sensitivity']:<16} | {r['specificity']:<16} | "
            f"{r['f1']:<16} | {r['auroc']:<16} | {r['auprc']:<16}"
        )

    append_results_md(results_md, summary_rows)
    print(f"\nAppended {len(summary_rows)} rows to {results_md} and saved checkpoints in {ckpt_dir}")


if __name__ == "__main__":
    main()
