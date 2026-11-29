import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report


# Load dataset
data = pd.read_csv("clip_acoustic_stats.csv")

# Keep three classes for the college project
data = data[data["label"].isin(["background", "cargo", "tug"])].copy()

# Acoustic features
features = [
    "rms_dbfs",
    "peak_dbfs",
    "centroid_hz",
    "lowband_frac",
    "band_db_20_200",
    "band_db_200_1k",
    "band_db_1k_8k",
    "frame_rms_p50_dbfs",
    "frame_rms_p95_dbfs",
    "frame_rms_max_dbfs",
    "spectral_flux",
]

# Handle invalid values
data[features] = data[features].replace(
    [float("inf"), -float("inf")], float("nan")
)

# Use the dataset's predefined splits
train_data = data[data["split"] == "train"]
test_data = data[data["split"] == "test"]

X_train = train_data[features]
y_train = train_data["label"]

X_test = test_data[features]
y_test = test_data["label"]

# Build the model
model = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
    ),
)

# Train
print("Training SONAR-X classifier...")
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

print("\nTest recordings:", len(test_data))
print("Accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# Save trained model and feature names
joblib.dump(
    {"model": model, "features": features},
    "sonar_classifier.joblib",
)

print("\nModel saved as sonar_classifier.joblib")
