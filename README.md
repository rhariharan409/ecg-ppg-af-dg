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
