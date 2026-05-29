# ECG Muscle Noise Prediction with Neural Networks

Two projects exploring neural network architectures for modelling and predicting
**electromyographic (muscle) noise** in ECG signals — a prerequisite for
building realistic ECG simulators used in cardiovascular research.

**Dataset:** MIT-BIH Noise Stress Test Database — 30-minute muscle noise
recording at 360 Hz, from
[PhysioNet](https://physionet.org/content/nstdb/1.0.0/) (Moody et al., 1984).

---

## Projects

### Project 1 — MLP Architecture Optimisation

> `project1_mlp/neural_network_tuning.ipynb`

Finds the best feedforward neural network (MLP) architecture for time-series
forecasting of muscle noise using **Hyperband** automated hyperparameter tuning.

**Pipeline:**
- Signal preprocessing in MATLAB: DC removal → 3rd-order Butterworth high-pass
  (10 Hz) → IIR bandstop (30 Hz)
- ACF / PACF analysis to determine optimal lag → Hankel matrix (p = 12)
- Architecture search: 1–6 hidden layers, 32–512 neurons/layer
- Optimizer comparison: Adam vs SGD
- Hyperparameter tuning via **Hyperband** (KerasTuner) over ~12.5M combinations

**Best model:** 2 hidden layers (96 → 160 → 416 neurons), Adam, no dropout

| Metric | Best model | Simple baseline (1 layer, 32 neurons) |
|--------|-----------|---------------------------------------|
| MSE    | 8.36      | 10.82                                 |
| MAE    | 1.79      | 1.97                                  |
| R²     | 0.937     | 0.919                                 |

---

### Project 2 — LSTM Architecture Comparison

> `project2_lstm/lstm_comparison.ipynb`

Compares three LSTM-based architectures on the same muscle noise signal,
evaluating whether depth and bidirectionality improve predictive performance.

**Models evaluated:**

| Architecture  | MSE   | MAE   | R²    | Notes                         |
|---------------|-------|-------|-------|-------------------------------|
| Simple LSTM   | 0.083 | 0.169 | 0.924 | 1 hidden layer, 32 units      |
| BiLSTM        | 0.082 | 0.167 | 0.925 | Processes sequence both ways  |
| Stacked LSTM  | 0.072 | 0.160 | 0.933 | 2 layers, best overall        |

> Metrics are on normalised data (zero mean, unit variance); Project 1 metrics
> are on the original signal scale.

**Best model:** Stacked LSTM — best MSE, MAE and R², with strong generalisation.

---

## Repository Structure

```
├── generate_data.py              # Python preprocessing script (no MATLAB needed)
├── project1_mlp/
│   ├── neural_network_tuning.ipynb
│   ├── requirements.txt
│   └── report.pdf
├── project2_lstm/
│   ├── preprocessing.m           # Original MATLAB preprocessing + Hankel matrix
│   ├── lstm_comparison.ipynb
│   ├── requirements.txt
│   └── report.pdf
└── data/
    ├── mam.mat                   # Raw MIT-BIH muscle noise recording (2.6 MB)
    ├── mam.hea                   # PhysioNet header
    └── README.md                 # Data description and citation
```

---

## How to Run

### 1. Generate the preprocessed data

The notebooks require `data/muscle_noise_hankel.xlsx` — a Hankel matrix built
from the filtered signal. Generate it with either:

**Python (recommended — no MATLAB required):**
```bash
pip install scipy pandas numpy openpyxl
python generate_data.py
# Runtime: ~2–4 minutes
```

**MATLAB (R2021a+):**
```matlab
cd project2_lstm
preprocessing   % writes ../data/muscle_noise_hankel.xlsx
```

### 2. Run Project 1 — MLP

```bash
pip install -r project1_mlp/requirements.txt
cd project1_mlp
jupyter notebook neural_network_tuning.ipynb
```

> The Hyperband search is long (hours on first run). Results are cached in
> `tuner_results_Hyperband/` and reused on subsequent runs.

### 3. Run Project 2 — LSTM

```bash
pip install -r project2_lstm/requirements.txt
cd project2_lstm
jupyter notebook lstm_comparison.ipynb
```

---

## Dataset

> Moody GB, Muldrow WE, Mark RG. A noise stress test for arrhythmia detectors.
> *Computers in Cardiology* 1984; 11:381–384.

PhysioNet: https://physionet.org/content/nstdb/1.0.0/

---

## Authors

Silvia Mastracci · Beatriz Guerra  
DETI — Universidade de Aveiro, 2024
