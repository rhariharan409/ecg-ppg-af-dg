# Results & Experiment Log

## Dataset notes

| Dataset | Patients | Sampling rate | AF/non-AF balance | Annotation format | Access status |
| --- | --- | --- | --- | --- | --- |
| MIMIC PERform AF (Zenodo 6807403 / v2.0 15906524) | 35 | 125 Hz | 19 AF / 16 non-AF (54.3% / 45.7%) | Per-subject label | Open (downloaded WFDB zips, MD5 verified) |
| Long-term ECG & Wrist PPG AF (Zenodo 11242869 / latest 23921320) | 39 (35 w/ PPG) | ECG 500 Hz; PPG 100 Hz | AF burden uncomputed (ECG .mat not downloaded) | Beat-to-beat AF labels in XXX_ECG.mat (MATLAB v7.3) | Open (CC BY-NC-SA 4.0; 62.71 GB total; metadata + 006_PPG.mat downloaded) |

## Experiment log

| Date | Model | Settings | Sensitivity | Specificity | F1 | AUROC | AUPRC | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-29 | 1D-CNN (ecg) | 5-fold StratifiedGroupKFold (subject), 30ep, AdamW lr=1e-3, BS=32, seed=42 | 0.7983 ± 0.3199 | 0.3883 ± 0.5318 | 0.6596 ± 0.1692 | 0.5641 ± 0.2115 | 0.6168 ± 0.2242 | MIMIC PERform AF (35 subjs, 1399 wins); Subj AUROC=0.5263 |
| 2026-12-29 | 1D-CNN (ppg) | 5-fold StratifiedGroupKFold (subject), 30ep, AdamW lr=1e-3, BS=32, seed=42 | 0.8417 ± 0.1391 | 0.4208 ± 0.3341 | 0.7230 ± 0.1455 | 0.6812 ± 0.2054 | 0.7281 ± 0.2307 | MIMIC PERform AF (35 subjs, 1399 wins); Subj AUROC=0.6480 |
| 2026-12-29 | 1D-CNN (fusion) | 5-fold StratifiedGroupKFold (subject), 30ep, AdamW lr=1e-3, BS=32, seed=42 | 0.8150 ± 0.3248 | 0.3833 ± 0.4978 | 0.6681 ± 0.1997 | 0.6112 ± 0.2509 | 0.6397 ± 0.2406 | MIMIC PERform AF (35 subjs, 1399 wins); Subj AUROC=0.4803 |
| 2026-12-29 | 1D-CNN (fusion_aug) | 5-fold StratifiedGroupKFold (subject), 30ep, AdamW lr=1e-3, BS=32, seed=42; aug: noise+wander+scale+<=1s shift+drop | 0.5596 ± 0.4408 | 0.4317 ± 0.3639 | 0.4747 ± 0.3089 | 0.5370 ± 0.3160 | 0.6011 ± 0.2505 | MIMIC PERform AF (35 subjs, 1399 wins); Subj AUROC=0.4967 |
| 2026-12-29 | LogReg-Rhythm (ecg) | 5-fold StratifiedGroupKFold (subject), StandardScaler+LogReg(balanced), 5 IBI feats/mod, seed=42 | 0.9446 ± 0.0668 | 0.8958 ± 0.1365 | 0.9341 ± 0.0497 | 0.9737 ± 0.0306 | 0.9748 ± 0.0309 | Subj fold AUROC=1.0000 ± 0.0000; OOF Subj Sens=0.9474, Spec=0.9375, F1=0.9474, AUROC=0.9836, AUPRC=0.9853 |
| 2026-12-29 | LogReg-Rhythm (ppg) | 5-fold StratifiedGroupKFold (subject), StandardScaler+LogReg(balanced), 5 IBI feats/mod, seed=42 | 0.9600 ± 0.0363 | 0.8825 ± 0.1434 | 0.9370 ± 0.0413 | 0.9488 ± 0.0782 | 0.9496 ± 0.0836 | Subj fold AUROC=0.9333 ± 0.1491; OOF Subj Sens=1.0000, Spec=0.9375, F1=0.9744, AUROC=0.9375, AUPRC=0.8633 |
| 2026-12-29 | LogReg-Rhythm (fusion) | 5-fold StratifiedGroupKFold (subject), StandardScaler+LogReg(balanced), 5 IBI feats/mod, seed=42 | 0.9804 ± 0.0166 | 0.9600 ± 0.0375 | 0.9754 ± 0.0153 | 0.9938 ± 0.0054 | 0.9950 ± 0.0044 | Subj fold AUROC=1.0000 ± 0.0000; OOF Subj Sens=1.0000, Spec=1.0000, F1=1.0000, AUROC=1.0000, AUPRC=1.0000 |
| 2026-12-29 | LogReg-Rhythm-v2 (ecg) | v2: xqrs_detect+50ms |ECG| snap; 5-fold StratifiedGroupKFold, StandardScaler+LogReg(balanced), seed=42 | 0.9850 ± 0.0157 | 0.9704 ± 0.0446 | 0.9813 ± 0.0226 | 0.9925 ± 0.0088 | 0.9942 ± 0.0073 | Subj fold AUROC=1.0000 ± 0.0000; OOF Subj Sens=1.0000, Spec=1.0000, F1=1.0000, AUROC=1.0000, AUPRC=1.0000 |
| 2026-12-29 | LogReg-Rhythm-v2 (ppg) | v2: xqrs_detect+50ms |ECG| snap; 5-fold StratifiedGroupKFold, StandardScaler+LogReg(balanced), seed=42 | 0.9600 ± 0.0363 | 0.8825 ± 0.1434 | 0.9370 ± 0.0413 | 0.9488 ± 0.0782 | 0.9496 ± 0.0836 | Subj fold AUROC=0.9333 ± 0.1491; OOF Subj Sens=1.0000, Spec=0.9375, F1=0.9744, AUROC=0.9375, AUPRC=0.8633 |
| 2026-12-29 | LogReg-Rhythm-v2 (fusion) | v2: xqrs_detect+50ms |ECG| snap; 5-fold StratifiedGroupKFold, StandardScaler+LogReg(balanced), seed=42 | 0.9867 ± 0.0164 | 0.9406 ± 0.0620 | 0.9639 ± 0.0471 | 0.9947 ± 0.0069 | 0.9957 ± 0.0059 | Subj fold AUROC=1.0000 ± 0.0000; OOF Subj Sens=1.0000, Spec=1.0000, F1=1.0000, AUROC=1.0000, AUPRC=1.0000 |
