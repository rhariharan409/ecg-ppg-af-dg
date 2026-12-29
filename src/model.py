"""1D CNN encoders and concatenation fusion classifier for ECG/PPG AF detection."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvEncoder1D(nn.Module):
    """Lightweight 1D CNN encoder extracting beat-morphology and rhythm-variability features."""

    def __init__(self, embed_dim: int = 64, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=11, padding=5, bias=False),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=4),
            nn.Conv1d(16, 32, kernel_size=9, padding=4, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=4),
            nn.Conv1d(32, 64, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=4),
            nn.Conv1d(64, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
        )
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.proj = nn.Sequential(
            nn.Linear(128, embed_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        h = self.features(x)
        pooled = torch.cat([self.avg_pool(h).squeeze(-1), self.max_pool(h).squeeze(-1)], dim=-1)
        return self.proj(pooled)


class MultimodalAFNet(nn.Module):
    """Unimodal ('ecg' or 'ppg') or late-concatenation multimodal ('fusion') AF classifier."""

    VALID_MODES = ("ecg", "ppg", "fusion")

    def __init__(self, mode: str = "fusion", embed_dim: int = 64, dropout: float = 0.3) -> None:
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Expected one of {self.VALID_MODES}.")
        self.mode = mode

        if mode in ("ecg", "fusion"):
            self.ecg_encoder = ConvEncoder1D(embed_dim=embed_dim, dropout=dropout)
        if mode in ("ppg", "fusion"):
            self.ppg_encoder = ConvEncoder1D(embed_dim=embed_dim, dropout=dropout)

        if mode == "fusion":
            self.classifier = nn.Sequential(
                nn.Linear(2 * embed_dim, 32),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(32, 1),
            )
        else:
            self.classifier = nn.Linear(embed_dim, 1)

    def forward(self, ecg: torch.Tensor | None = None, ppg: torch.Tensor | None = None) -> torch.Tensor:
        if self.mode == "ecg":
            if ecg is None:
                raise ValueError("ecg input is required for mode='ecg'.")
            feat = self.ecg_encoder(ecg)
        elif self.mode == "ppg":
            if ppg is None:
                raise ValueError("ppg input is required for mode='ppg'.")
            feat = self.ppg_encoder(ppg)
        else:
            if ecg is None or ppg is None:
                raise ValueError("Both ecg and ppg inputs are required for mode='fusion'.")
            feat = torch.cat([self.ecg_encoder(ecg), self.ppg_encoder(ppg)], dim=-1)
        return self.classifier(feat).squeeze(-1)
