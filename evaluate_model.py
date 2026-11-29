
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RNG = np.random.default_rng(42)
SAMPLE_RATE = 8000
WINDOW_SIZE = 2048


def make_normal_audio():
    """Simulated background underwater noise."""
    t = np.arange(WINDOW_SIZE) / SAMPLE_RATE
    signal = RNG.normal(0, 0.12, WINDOW_SIZE)
    frequency = RNG.uniform(100, 900)
    signal += RNG.uniform(0.05, 0.25) * np.sin(
        2 * np.pi * frequency * t
    )
    return signal


def make_anomalous_audio():
    """Simulated unusual tonal or impulsive acoustic event."""
    t = np.arange(WINDOW_SIZE) / SAMPLE_RATE
    signal = RNG.normal(0, 0.12, WINDOW_SIZE)

    if RNG.random() < 0.5:
        frequency = RNG.uniform(1500, 3500)
        signal += RNG.uniform(0.5, 1.0) * np.sin(
            2 * np.pi * frequency * t
        )
    else:
        signal[RNG.integers(100, WINDOW_SIZE - 100)] += RNG.uniform(
            2.0, 4.0
        )

    return signal


def extract_features(signal):
    spectrum = np.abs(np.fft.rfft(signal))
    frequencies = np.fft.rfftfreq(
        len(signal), d=1 / SAMPLE_RATE
    )
    power = spectrum ** 2

    centroid = (
        np.sum(frequencies * spectrum) / (np.sum(spectrum) + 1e-10)
    )

    return [
        np.sqrt(np.mean(signal ** 2)),
        np.std(signal),
        np.mean(np.abs(np.diff(signal))),
        centroid,
        np.max(power),
    ]


# Build a reproducible labeled synthetic dataset.
features = []
labels = []

for _ in range(600):
    features.append(extract_features(make_normal_audio()))
    labels.append(0)

for _ in range(200):
    features.append(extract_features(make_anomalous_audio()))
    labels.append(1)

X = np.asarray(features)
y = np.asarray(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y,
)

# Train only on normal training examples.
scaler = StandardScaler()
X_train_normal = X_train[y_train == 0]
X_train_normal = scaler.fit_transform(X_train_normal)
X_test_scaled = scaler.transform(X_test)

print("\n========== CONTAMINATION COMPARISON ==========")

for rate in [0.02, 0.03, 0.04, 0.05, 0.07, 0.10]:
    model = IsolationForest(
        n_estimators=150,
        contamination=rate,
        random_state=42,
    )

    model.fit(X_train_normal)
    predictions = (model.predict(X_test_scaled) == -1).astype(int)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    print(
        f"Contamination={rate:.2f} | "
        f"Precision={precision:.3f} | "
        f"Recall={recall:.3f} | "
        f"F1={f1:.3f}"
    )

print("\n========== SONAR-X MODEL EVALUATION ==========")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples:  {len(X_test)}")
print(f"Actual anomalies in test set: {np.sum(y_test == 1)}")

print("\nConfusion matrix:")
print("Rows = actual [normal, anomaly]")
print("Columns = predicted [normal, anomaly]")
print(confusion_matrix(y_test, predictions, labels=[0, 1]))

print("\nEvaluation metrics:")
print(f"Precision: {precision_score(y_test, predictions, zero_division=0):.3f}")
print(f"Recall:    {recall_score(y_test, predictions, zero_division=0):.3f}")
print(f"F1-score:  {f1_score(y_test, predictions, zero_division=0):.3f}")

print("\nFull classification report:")
print(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Normal", "Anomaly"],
        zero_division=0,
    )
)

print("\nNote: Results measure performance on simulated data only.")
