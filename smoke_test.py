import pathlib
import joblib
import numpy as np

assert pathlib.Path("app.py").exists(), "Missing app.py"
assert pathlib.Path("sonar_classifier.joblib").exists(), "Missing model"
model = joblib.load("sonar_classifier.joblib")
sig = np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16000))
print("Smoke test passed: model loaded and test signal generated (", sig.shape, ")")
