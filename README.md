# St. Petersburg INCART 12-Lead ECG Preprocessing & Annotation EDA

A Google Colab / Jupyter notebook workflow for downloading, validating, inspecting, and preparing heartbeat windows from the **St. Petersburg INCART 12-lead Arrhythmia Database** (`incartdb`) using `wfdb`, `scipy`, `matplotlib`, and `PyTorch`.

## What This Notebook Currently Does
- Installs and imports `wfdb`, `numpy`, `pandas`, `scipy`, `matplotlib`, and `torch`, with CUDA/seed setup (`SEED = 42`).
- Configures preprocessing parameters for 12-lead ECGs sampled at **257 Hz**:
  - Heartbeat window: `0.25 s` pre-beat (`64` samples) + `0.45 s` post-beat (`116` samples) = `180` samples per lead (`(12, 180)` input shape).
  - Bandpass filter constants: `0.5–40.0 Hz`, 4th-order Butterworth (`LOWCUT`, `HIGHCUT`, `FILTER_ORDER`).
- Downloads `incartdb` into `/content/data/incartdb` with retry logic and verifies `.dat`, `.hea`, and `.atr` files across 75 recordings.
- Validates sample record readability (e.g., `I01`, `I10`) and plots a 10-second Lead II trace with beat annotation markers.
- Aggregates annotation symbol counts across all 75 recordings (`175,919` total annotations across `11` distinct symbols, led by `N` at `150,410` and `V` at `20,013`).

## Quick Start (Google Colab)
1. Open the notebook in Google Colab (GPU runtime optional for EDA, recommended once PyTorch training is added).
2. Run the cells in order to install `wfdb`, download `incartdb`, and generate the plots and summary table.
