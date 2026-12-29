# Domain-Generalised Multimodal ECG-PPG Fusion for Atrial Fibrillation Detection

Research prototype for detecting atrial fibrillation from synchronised electrocardiogram (ECG) and photoplethysmogram (PPG) signals.
Focuses on multimodal feature and representation fusion strategies across heterogeneous acquisition devices and patient cohorts.
Aims to improve out-of-domain generalisation when deploying models across unseen datasets and clinical environments.

## Folder Structure

```text
ecg-ppg-af-dg/
├── app/                # Prototype application (e.g., Streamlit demo)
├── checkpoints/        # Saved model weights (.pt files ignored by git)
├── data/
│   ├── raw/            # Raw datasets (ignored by git)
│   └── processed/      # Preprocessed signals and splits (ignored by git)
├── notebooks/          # Exploratory analysis and prototyping notebooks
├── results/            # Evaluation outputs, plots, and metrics
├── src/                # Source code and setup verification scripts
├── .gitignore
├── README.md
├── requirements.txt
└── RESULTS.md
```

## Setup

1. Create a virtual environment:
   ```bash
   python -m venv .venv
   ```

2. Activate the virtual environment:
   - Windows (PowerShell):
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   - macOS / Linux:
     ```bash
     source .venv/bin/activate
     ```

3. Upgrade `pip` and install dependencies:
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Verify the environment:
   ```bash
   python src/check_setup.py
   ```

## Results

- **In-domain (MIMIC PERform AF, 5-fold subject-grouped CV, 35 ICU subjects / 1,399 30 s windows):**
  - Raw 1D CNN baselines (`src/train.py`) struggled to generalise across subjects (`AUROC` `0.5641` ECG, `0.6812` PPG, `0.6112` fusion, `0.5370` augmented fusion).
  - Beat-interval rhythm logistic regression (`src/rhythm_v2.py`: `xqrs_detect` + 50 ms `|ECG|` snap and prominence-based PPG peaks) achieved strong separation: `AUROC` `0.9925 ± 0.0088` (ECG), `0.9488 ± 0.0782` (PPG), and `0.9947 ± 0.0069` (fusion), with `1.0000` subject-level pooled OOF AUROC for ECG and fusion.
- **Zero-shot cross-domain (Zenodo 23921320 wrist subset: subjects `006`, `028`, `031`; `3,692` kept / `4,075` rejected windows):**
  - Pooled window metrics dropped to `AUROC` `0.7913` (`Sens=0.7452`, `Spec=0.7937`) for ECG, `0.7540` (`Sens=0.5605`, `Spec=0.8162`) for PPG, and `0.7956` (`Sens=0.6529`, `Spec=0.8387`) for fusion.

## Limitations

- **Research prototype only — not for medical diagnosis:** Frozen models are trained solely on 35 ICU patients (20-minute clean recordings, per-subject binary labels).
- **Limited wrist evaluation sample:** Cross-domain evaluation covers only 3 subjects (`006`, `028`, `031`), with **all 314 AF windows coming from a single subject (`006`)** and `52.5%` (`4,075 / 7,767`) of candidate windows rejected due to NaNs, flat dropouts, or low peak counts.
- **Domain & signal-quality sensitivity:** Ambulatory wrist PPG motion artifacts, `coarse` (`±1 s`) vs. `beat` (`±0.05 s`) synchronization differences, and occasional ECG T-wave double-counting or missed QRS detections substantially reduce cross-domain sensitivity and specificity compared to ICU data.
- **No cross-domain retraining or threshold calibration:** Wrist evaluation used the frozen MIMIC PERform models at a fixed `0.5` probability threshold without domain adaptation.
