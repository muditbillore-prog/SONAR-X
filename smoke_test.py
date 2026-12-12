import pathlib
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

assert pathlib.Path("app.py").exists(), "Missing app.py"
assert pathlib.Path("sonar_classifier.joblib").exists(), "Missing model"
bundle = joblib.load("sonar_classifier.joblib")
assert isinstance(bundle, dict) and "model" in bundle and "features" in bundle
model = bundle["model"]
features = bundle["features"]
row = pd.DataFrame([np.linspace(-20.0, 1.0, len(features))], columns=features)
pred = model.predict(row)[0]
assert pred in model.classes_, f"Unexpected prediction: {pred}"
probs = model.predict_proba(row)[0]
assert len(probs) == len(model.classes_) and abs(float(probs.sum()) - 1.0) < 1e-6
iso_cols = ["rms_energy", "std_dev", "mean_abs_diff", "spectral_centroid", "peak_spectral_power"]
iso_data = pd.DataFrame(np.random.default_rng(42).normal(size=(25, len(iso_cols))), columns=iso_cols)
iso_labels = IsolationForest(contamination=0.10, random_state=42).fit_predict(iso_data)
assert set(np.unique(iso_labels)).issubset({-1, 1})
import importlib.util
spec = importlib.util.spec_from_file_location("convert_audio", "convert_audio.py")
conv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conv)
try:
    conv.load_audio_mono(pathlib.Path("__nonexistent_sonar_test__.wav"))
    raise AssertionError("Expected FileNotFoundError for missing audio file")
except FileNotFoundError:
    pass
print(f"Smoke test passed: pred={pred!r}, prob_sum={probs.sum():.4f}, iso_anomalies={(iso_labels == -1).sum()}/{len(iso_labels)}")
