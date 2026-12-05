# SONAR-X — Underwater Acoustic Monitoring System

## Overview

SONAR-X is a Python research prototype for underwater acoustic exploration, featuring a Streamlit dashboard and standalone scripts for preprocessing, feature analysis, stability and holdout testing, classifier evaluation, and anomaly plotting.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m streamlit run app.py
```

## Notes & Limitations

- Window features (RMS energy, standard deviation, mean absolute difference, spectral centroid, peak spectral power) are scored with Isolation Forest for exploratory review.
- Experimental classification and plotting scripts are separate from the dashboard and not validated for operational or safety-critical use.

## Project Structure & Quick Verification

- `app.py` — Interactive Streamlit dashboard for signal simulation, WAV inspection, and anomaly detection.
- `smoke_test.py` — End-to-end verification check for core artifacts and model loading.
- `sonar_classifier.joblib` — Pretrained acoustic vessel classifier.

Run the quick verification check from the project root:

```bash
python smoke_test.py
```
