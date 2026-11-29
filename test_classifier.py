import pandas as pd
import joblib

# Load the trained model
saved = joblib.load("sonar_classifier.joblib")
model = saved["model"]
features = saved["features"]

# Load recording-level acoustic features
data = pd.read_csv("clip_acoustic_stats.csv")

# Test one recording from each supported class
samples = (
    data[data["label"].isin(["background", "cargo", "tug"])]
    .groupby("label", group_keys=False)
    .head(1)
)

X = samples[features]
predictions = model.predict(X)

print("\nSONAR-X CLASSIFIER TEST")
print("-" * 35)

for actual, predicted in zip(samples["label"], predictions):
    print(f"Actual: {actual:12} | Predicted: {predicted}")

print("\nTesting complete.")

