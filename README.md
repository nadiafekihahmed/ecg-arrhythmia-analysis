# Beyond Arrhythmia Classification: An Attention-Based Deep Learning Framework for Robust and Explainable ECG Analysis

A Google Colab / Jupyter Notebook workflow for preprocessing, analyzing, classifying, and evaluating ECG heartbeat signals from the **St. Petersburg INCART 12-lead Arrhythmia Database** using `WFDB`, `SciPy`, `NumPy`, `Pandas`, `Matplotlib`, and `PyTorch`.

The project investigates deep learning approaches for ECG heartbeat classification, combining multi-scale convolutional feature extraction with Transformer-based temporal modeling, while exploring model robustness under different noise conditions and attention-based analysis.

## What This Notebook Currently Does

- **Dataset acquisition and exploration:** Downloads and inspects the INCART database, validates ECG recordings and annotations, and analyzes annotation distributions across the dataset.
- **ECG preprocessing:** Applies a fourth-order Butterworth bandpass filter (0.5–40 Hz) to reduce unwanted signal components.
- **Heartbeat segmentation:** Extracts heartbeat-centered windows using 0.25 seconds before and 0.45 seconds after each annotated beat.
- **Multichannel representation:** Processes 12-lead ECG segments sampled at 257 Hz, with 180 samples per heartbeat and an input shape of `(12, 180)`.
- **Annotation processing:** Maps ECG heartbeat annotations into the target classification categories used for model training and evaluation.
- **Data preparation:** Performs normalization, class distribution analysis, and patient-level data splitting to reduce the risk of data leakage.
- **Baseline classification:** Implements a conventional 1D CNN to establish a reference performance.
- **Advanced architectures:** Explores multi-scale 1D CNN feature extraction and a hybrid CNN–Transformer architecture for learning morphological and temporal representations.
- **Model training and comparison:** Trains and evaluates the architectures using classification metrics, including accuracy, precision, recall, F1-score, and macro-F1.
- **Noise robustness evaluation:** Investigates model behavior under different synthetic ECG noise conditions and signal-to-noise ratios (SNR).
- **Attention analysis:** Visualizes Transformer attention patterns and explores attention rollout to investigate the temporal regions emphasized by the model.
- **Performance visualization:** Generates confusion matrices, classification reports, training curves, and comparative evaluation plots.

## Dataset

**St. Petersburg INCART 12-lead Arrhythmia Database**

The project uses the publicly available INCART database from PhysioNet.

Dataset characteristics:

| Property | Description |
|---|---|
| Recordings | 75 |
| Unique patients | 32 |
| ECG leads | 12 |
| Sampling frequency | 257 Hz |
| Total annotations | 175,919 |
| Distinct annotation symbols | 11 |
| Heartbeat window | 180 samples per lead |

The database contains annotated multichannel ECG recordings collected from patients with cardiac abnormalities.

Annotation distributions are explored before selecting and mapping the target heartbeat categories for classification.

Dataset source: [PhysioNet – INCART 12-lead Arrhythmia Database](https://physionet.org/content/incartdb/1.0.0/)

## ECG Preprocessing Configuration

The following parameters are used in the preprocessing pipeline:

| Parameter | Value |
|---|---|
| Sampling rate | 257 Hz |
| Number of leads | 12 |
| Pre-beat window | 0.25 seconds |
| Post-beat window | 0.45 seconds |
| Segment length | 180 samples |
| Filter type | Butterworth bandpass |
| Filter order | 4 |
| Low cutoff frequency | 0.5 Hz |
| High cutoff frequency | 40 Hz |

Each extracted heartbeat is represented as a multichannel ECG segment of shape `(12, 180)`.

## Deep Learning Architectures

The project explores different neural network architectures to investigate their ability to learn meaningful ECG representations.

### 1. Baseline 1D CNN

A conventional one-dimensional CNN serves as the baseline model.

It extracts local morphological patterns from ECG signals using convolutional layers and provides a reference for comparing the more advanced architectures.

### 2. Multi-Scale CNN

The multi-scale architecture investigates the extraction of ECG morphological features at different temporal scales.

Using convolutional operations with different receptive fields allows the model to learn patterns at multiple levels of temporal resolution.

### 3. Hybrid CNN–Transformer

The hybrid architecture combines convolutional feature extraction with Transformer-based temporal modeling.

Its main components include:

- **Multi-scale CNN:** Extracts local morphological features from the ECG signal.
- **Temporal representation:** Organizes extracted features into sequences of temporal representations.
- **Transformer encoder:** Uses self-attention to capture relationships between different temporal regions.
- **Classification head:** Produces predictions for the target heartbeat categories.

The objective is to investigate the contribution of attention-based temporal modeling beyond conventional convolutional feature extraction.

## Noise Robustness Experiments

ECG signals can be affected by different sources of noise, which may alter waveform morphology and negatively impact classification performance.

The project investigates model robustness under synthetic signal degradation, including:

- Gaussian noise.
- Baseline wander.
- Muscle artifacts.

Experiments consider different signal-to-noise ratio (SNR) levels to evaluate how classification performance changes as signal quality deteriorates.

The evaluation also investigates noise-aware training and augmentation strategies, comparing model behavior on clean and noisy ECG signals.

## Model Evaluation

Models are evaluated using complementary classification metrics:

- **Accuracy:** Overall proportion of correctly classified heartbeats.
- **Precision:** Reliability of positive predictions for each class.
- **Recall:** Ability to identify actual instances of each class.
- **F1-score:** Harmonic mean of precision and recall.
- **Macro-F1:** Average F1-score across classes, giving equal importance to each class.
- **Confusion Matrix:** Provides a detailed view of classification errors between heartbeat categories.

Particular attention is given to macro-F1 because of the class imbalance present in ECG heartbeat datasets.

Performance comparisons also examine the degradation between clean and noisy evaluation conditions.

## Attention-Based Analysis

The Transformer component provides attention representations that can be explored to better understand the model's temporal processing.

The analysis investigates:

- Attention weights across temporal representations.
- Attention rollout across Transformer layers.
- Temporal regions receiving greater attention.
- Attention behavior under different signal conditions.

These visualizations provide an exploratory perspective on the learned representations and should not be interpreted as definitive clinical explanations.

## Quick Start (Google Colab)

1. Open the project notebook in Google Colab.
2. Select a Python runtime. A GPU runtime is recommended for deep learning training.
3. Run the installation and import cells.
4. Execute the dataset acquisition and preprocessing sections.
5. Run the model training and evaluation cells in order.
6. Explore the comparative results, noise robustness experiments, and attention visualizations.

**Note:** Dataset downloading and model training may take time depending on the runtime and available hardware.

## Technology Stack

- **Programming Language:** Python
- **Deep Learning:** PyTorch
- **ECG Data Handling:** WFDB
- **Signal Processing:** SciPy
- **Data Manipulation:** NumPy, Pandas
- **Visualization:** Matplotlib
- **Development Environment:** Google Colab / Jupyter Notebook

## Limitations

- The dataset contains a limited number of unique patients, which may restrict generalization.
- Class imbalance can affect the reliability of predictions for less frequent heartbeat categories.
- Synthetic noise does not fully represent all real-world ECG acquisition conditions.
- Attention visualizations provide insights into learned representations but do not establish clinical interpretability.
- The framework is intended for academic research and educational purposes, not clinical diagnosis.

## References

- [St. Petersburg INCART 12-lead Arrhythmia Database – PhysioNet](https://physionet.org/content/incartdb/1.0.0/)
- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [WFDB Documentation](https://wfdb.readthedocs.io/)
