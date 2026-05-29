"""
generate_data.py
----------------
Python replacement for project2_lstm/preprocessing.m

Reads the raw MIT-BIH muscle noise recording (data/mam.mat), applies the same
signal processing pipeline used in the original MATLAB script, and writes the
resulting Hankel matrix to data/muscle_noise_hankel.xlsx — the file consumed
by both Jupyter notebooks.

Pipeline (matches preprocessing.m exactly):
  1. Load first channel of mam.mat
  2. Remove DC component (subtract mean)
  3. 3rd-order Butterworth high-pass filter, cutoff 10 Hz
  4. 2nd-order IIR Butterworth bandstop filter, centred at 30 Hz
  5. Build Hankel matrix with lag p = 12
  6. Save to Excel (no header, no index — matches MATLAB writematrix output)

Usage:
    pip install -r requirements.txt
    python generate_data.py

Output:
    data/muscle_noise_hankel.xlsx  (~55 MB, 649 988 rows × 13 columns)
    Columns 0–11 : input features (x_t, x_{t+1}, ..., x_{t+11})
    Column 12    : target value   (x_{t+12})

Runtime: ~2–4 minutes (dominated by Excel serialisation).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import scipy.signal


FS = 360          # sampling rate (Hz)
P = 12            # Hankel lag — chosen from ACF/PACF analysis (see report)
DATA_DIR = Path(__file__).parent / "data"


def load_signal(mat_path: Path) -> np.ndarray:
    """Return the first channel of mam.mat as a 1-D float64 array."""
    mat = scipy.io.loadmat(mat_path)
    x = mat["val"][0, :].astype(np.float64)
    print(f"  Loaded {len(x):,} samples ({len(x) / FS / 60:.1f} min at {FS} Hz)")
    return x


def remove_dc(x: np.ndarray) -> np.ndarray:
    """Subtract the signal mean to remove the DC component."""
    return x - x.mean()


def highpass_filter(x: np.ndarray, cutoff_hz: float = 10.0, order: int = 3) -> np.ndarray:
    """Zero-phase 3rd-order Butterworth high-pass filter (matches MATLAB filtfilt)."""
    nyq = FS / 2
    b, a = scipy.signal.butter(order, cutoff_hz / nyq, btype="high")
    return scipy.signal.filtfilt(b, a, x)


def bandstop_filter(x: np.ndarray, center_hz: float = 30.0) -> np.ndarray:
    """
    Zero-phase 2nd-order IIR Butterworth bandstop filter.

    Matches the MATLAB designfilt call in preprocessing.m:
        bw = 2/(Fs/2)
        designfilt('bandstopiir', 'FilterOrder', 2,
                   'HalfPowerFrequency1', 30-bw,
                   'HalfPowerFrequency2', 30+bw,
                   'DesignMethod', 'butter', 'SampleRate', Fs)
    """
    nyq = FS / 2
    bw = 2.0 / nyq                          # normalised bandwidth (~0.011 Hz)
    f1 = (center_hz - bw) / nyq
    f2 = (center_hz + bw) / nyq
    b, a = scipy.signal.butter(2, [f1, f2], btype="bandstop")
    return scipy.signal.filtfilt(b, a, x)


def build_hankel(x: np.ndarray, p: int = P) -> np.ndarray:
    """
    Build the Hankel matrix used as model input.

    Replicates MATLAB:  H = hankel(yy_filt(1:N-p), yy_filt(N-p:N))

    Returns array of shape (N-p, p+1):
      - first p columns  : input features (sliding window of past observations)
      - last column      : target value to predict
    """
    # sliding_window_view avoids copying data; equivalent to the Hankel construction
    H = np.lib.stride_tricks.sliding_window_view(x, window_shape=p + 1)
    return H   # shape: (N-p, p+1)


def save_to_excel(H: np.ndarray, out_path: Path) -> None:
    """Write Hankel matrix to Excel without header or index (matches MATLAB writematrix)."""
    print(f"  Writing {H.shape[0]:,} rows × {H.shape[1]} columns to {out_path.name} ...")
    print("  (This may take 2–4 minutes)")
    pd.DataFrame(H).to_excel(out_path, index=False, header=False)


def main() -> None:
    mat_path = DATA_DIR / "mam.mat"
    out_path = DATA_DIR / "muscle_noise_hankel.xlsx"

    if not mat_path.exists():
        raise FileNotFoundError(
            f"{mat_path} not found.\n"
            "Download mam.mat from https://physionet.org/content/nstdb/1.0.0/ "
            "and place it in the data/ directory."
        )

    print("Step 1/5  Loading signal ...")
    x = load_signal(mat_path)

    print("Step 2/5  Removing DC component ...")
    x = remove_dc(x)

    print("Step 3/5  Applying high-pass filter (10 Hz cutoff) ...")
    x = highpass_filter(x)

    print("Step 4/5  Applying bandstop filter (30 Hz) ...")
    x = bandstop_filter(x)

    print("Step 5/5  Building Hankel matrix and saving ...")
    H = build_hankel(x, p=P)
    save_to_excel(H, out_path)

    print(f"\nDone. Output: {out_path}")


if __name__ == "__main__":
    main()
