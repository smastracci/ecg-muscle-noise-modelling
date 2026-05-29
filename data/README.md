# Data

## Files

| File | Size | Description |
|------|------|-------------|
| `mam.mat` | 2.6 MB | Original muscle noise recording from MIT-BIH NSTDB |
| `mam.hea` | — | PhysioNet header file |
| `muscle_noise_hankel.xlsx` | ~55 MB | Preprocessed Hankel matrix (p=12), ready for model training |

## Source

`mam.mat` is from the **MIT-BIH Noise Stress Test Database** (NSTDB):

> Moody GB, Muldrow WE, Mark RG. A noise stress test for arrhythmia detectors.  
> *Computers in Cardiology* 1984; 11:381–384.

Download: https://physionet.org/content/nstdb/1.0.0/

## Regenerating the Hankel matrix

`muscle_noise_hankel.xlsx` is derived from `mam.mat` via the MATLAB script in `project2_lstm/preprocessing.m`.  
To regenerate it, run that script from the repo root with MATLAB R2021a or later.
