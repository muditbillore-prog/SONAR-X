
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

data = pd.read_csv("clip_acoustic_stats.csv")
classes = ["background", "cargo", "tug"]
data = data[data["label"].isin(classes)].copy()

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

data[features] = data[features].replace(
    [float("inf"), -float("inf")], float("nan")
)

train = data[data["split"].isin(["train", "val"])]
test = data[data["split"] == "test"]

model = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=3,
        random_state=42,
        class_weight="balanced",
    ),
)

model.fit(train[features], train["label"])
predictions = model.predict(test[features])

print("Final test recordings:", len(test))
print("Test accuracy:",
      round(accuracy_score(test["label"], predictions) * 100, 2), "%")

print("\nClassification report:")
print(classification_report(
    test["label"],
    predictions,
    labels=classes,
    zero_division=0,
))

print("Confusion matrix (rows=actual, columns=predicted):")
print(pd.DataFrame(
    confusion_matrix(test["label"], predictions, labels=classes),
    index=classes,
    columns=classes,
))

joblib.dump(
    {"model": model, "features": features},
    "sonar_classifier.joblib",
)

print("\nFinal model saved to sonar_classifier.joblib")
