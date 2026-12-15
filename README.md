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

- Five window features (`rms_energy`, `std_dev`, `mean_abs_diff`, `spectral_centroid`, `peak_spectral_power`) are scored with `IsolationForest` (`contamination=0.10`) for exploratory anomaly review.
- `sonar_classifier.joblib` provides a multi-class vessel classifier (`background`, `cargo`, `tug`) across 11 engineered features.
- `convert_audio.py` converts audio to mono `PCM_16` WAV via `soundfile` by default, with `librosa` treated as an optional dependency only when decoding `.mp3` inputs.
- Experimental classification and plotting scripts are separate from the dashboard and not validated for operational or safety-critical use.

## Project Structure & Quick Verification

- `app.py` — Interactive Streamlit dashboard for signal simulation, WAV inspection, and anomaly detection.
- `convert_audio.py` — Audio-to-WAV converter using `soundfile` and optional `librosa` MP3 support.
- `smoke_test.py` — End-to-end verification check for `app.py`, `sonar_classifier.joblib` probabilities, and `IsolationForest` sanity.
- `sonar_classifier.joblib` — Pretrained acoustic vessel classifier bundle (`model` and `features`).

Run the quick verification check from the project root:

```bash
.venv/Scripts/python.exe smoke_test.py
```

## Demo Runbook & Local Fixtures

- **Local WAV fixtures:** `background.wav`, `dolphin.wav`, `ship.wav`, and `whale.wav` in the repository root for offline inspection and testing.
- **Audio conversion:** Run `.venv/Scripts/python.exe convert_audio.py <input_audio> <output_wav>` to normalize inputs into mono `PCM_16` WAV files.
- **Streamlit walkthrough:** Start the dashboard with `.venv/Scripts/python.exe -m streamlit run app.py`, test the synthetic anomaly toggle in **Synthetic Simulation**, and inspect or export window metrics (`sonar_x_analysis.csv`) in **Upload WAV**.
- **Standalone scripts:** Run `baseline_test.py`, `inspect_audio_windows.py`, or `recording_comparison_test.py` via `.venv/Scripts/python.exe <script>.py` when checking batch or comparative behavior.

## Model & Evaluation Notes

- **Anomaly detection (`IsolationForest`):** Scores windowed signal features (`rms_energy`, `std_dev`, `mean_abs_diff`, `spectral_centroid`, `peak_spectral_power`) with `contamination=0.10` to surface outlier windows during exploratory review.
- **Vessel classification (`sonar_classifier.joblib`):** Loads the pretrained `model` and `features` bundle (11 engineered features) to output probability distributions across `background`, `cargo`, and `tug`.
- **Verification & scope:** Checked with `smoke_test.py` and standalone scripts (`baseline_test.py`, `inspect_audio_windows.py`, `recording_comparison_test.py`) on local WAV fixtures; built for research demonstration rather than operational or safety-critical use.
