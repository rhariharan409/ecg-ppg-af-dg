# Results & Experiment Log

## Dataset notes

| Dataset | Patients | Sampling rate | AF/non-AF balance | Annotation format | Access status |
| --- | --- | --- | --- | --- | --- |
| MIMIC PERform AF (Zenodo 6807403 / v2.0 15906524) | 35 | 125 Hz | 19 AF / 16 non-AF (54.3% / 45.7%) | Per-subject label | Open (downloaded WFDB zips, MD5 verified) |
| Long-term ECG & Wrist PPG AF (Zenodo 11242869 / latest 23921320) | 39 (35 w/ PPG) | ECG 500 Hz; PPG 100 Hz | AF burden uncomputed (ECG .mat not downloaded) | Beat-to-beat AF labels in XXX_ECG.mat (MATLAB v7.3) | Open (CC BY-NC-SA 4.0; 62.71 GB total; metadata + 006_PPG.mat downloaded) |

## Experiment log

| Date | Model | Settings | Sensitivity | Specificity | F1 | AUROC | AUPRC | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
