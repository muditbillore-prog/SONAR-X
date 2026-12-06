import pathlib
import joblib
import numpy as np
import pandas as pd

assert pathlib.Path("app.py").exists(), "Missing app.py"
assert pathlib.Path("sonar_classifier.joblib").exists(), "Missing model"
bundle = joblib.load("sonar_classifier.joblib")
assert isinstance(bundle, dict) and "model" in bundle and "features" in bundle
model = bundle["model"]
features = bundle["features"]
row = pd.DataFrame([np.linspace(-20.0, 1.0, len(features))], columns=features)
pred = model.predict(row)[0]
assert pred in model.classes_, f"Unexpected prediction: {pred}"
print(f"Smoke test passed: {len(features)} features -> predicted class {pred!r}")
