
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix
)

SAMPLE_RATE = 8000
WINDOW_SIZE = 2048
N_NORMAL = 600
N_ANOMALY = 200

FEATURE_NAMES = [
    "RMS Energy",
    "Standard Deviation",
    "Mean Absolute Difference",
    "Spectral Centroid",
    "Peak Spectral Power",
]


def extract_features(signal):
    signal = np.asarray(signal, dtype=float)

    rms = np.sqrt(np.mean(signal ** 2))
    std = np.std(signal)
    mean_diff = np.mean(np.abs(np.diff(signal)))

    spectrum = np.abs(np.fft.rfft(signal))
    frequencies = np.fft.rfftfreq(
        len(signal), d=1 / SAMPLE_RATE
    )

    centroid = (
        np.sum(frequencies * spectrum)
        / (np.sum(spectrum) + 1e-10)
    )
    peak_power = np.max(spectrum ** 2)

    return [rms, std, mean_diff, centroid, peak_power]


def generate_normal(rng):
    t = np.arange(WINDOW_SIZE) / SAMPLE_RATE
    noise = rng.normal(0, 0.16, WINDOW_SIZE)
    background = 0.025 * np.sin(2 * np.pi * 180 * t)
    return noise + background


def generate_anomaly(rng):
    t = np.arange(WINDOW_SIZE) / SAMPLE_RATE
    signal = rng.normal(0, 0.16, WINDOW_SIZE)

    if rng.random() < 0.5:
        signal += 0.8 * np.sin(2 * np.pi * 2400 * t)
    else:
        index = rng.integers(100, WINDOW_SIZE - 100)
        signal[index:index + 20] += 3.0

    return signal


def run_test(contamination):
    rng = np.random.default_rng(42)

    X_normal = np.array([
        extract_features(generate_normal(rng))
        for _ in range(N_NORMAL)
    ])

    X_anomaly = np.array([
        extract_features(generate_anomaly(rng))
        for _ in range(N_ANOMALY)
    ])

    X = np.vstack([X_normal, X_anomaly])
    y = np.concatenate([
        np.zeros(N_NORMAL, dtype=int),
        np.ones(N_ANOMALY, dtype=int)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    # Train scaling only on normal training samples
    normal_train = X_train[y_train == 0]

    scaler = StandardScaler()
    scaler.fit(normal_train)

    normal_scaled = scaler.transform(normal_train)
    test_scaled = scaler.transform(X_test)

    model = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=42
    )

    model.fit(normal_scaled)

    predictions = (model.predict(test_scaled) == -1).astype(int)

    return {
        "Contamination": contamination,
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "Accuracy": accuracy_score(y_test, predictions),
        "Confusion Matrix": confusion_matrix(
            y_test, predictions
        ).tolist()
    }


print("SONAR-X: Combined Feature Evaluation")
print("=" * 55)

results = []

for rate in [0.02, 0.03, 0.04, 0.05, 0.10]:
    results.append(run_test(rate))

df = pd.DataFrame(results)

print("\nPerformance comparison:")
print(
    df[[
        "Contamination",
        "Precision",
        "Recall",
        "F1 Score",
        "Accuracy"
    ]].to_string(
        index=False,
        formatters={
            "Precision": "{:.3f}".format,
            "Recall": "{:.3f}".format,
            "F1 Score": "{:.3f}".format,
            "Accuracy": "{:.3f}".format,
        }
    )
)

print("\nConfusion matrices:")
for result in results:
    print(
        f"\nContamination {result['Contamination']:.2f}: "
        f"{result['Confusion Matrix']}"
    )

df.drop(columns=["Confusion Matrix"]).to_csv(
    "combined_model_results.csv", index=False
)

print("\nSaved results to combined_model_results.csv")
print("Note: These are synthetic-data results, not real-world accuracy.")
