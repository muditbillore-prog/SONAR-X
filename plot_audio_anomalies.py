
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf

folder = Path(__file__).resolve().parent
results_file = folder / "audio_window_inspection.csv"

if not results_file.exists():
    raise FileNotFoundError(
        "Run inspect_audio_windows.py first."
    )

results = pd.read_csv(results_file)

files = {
    "Whale": "whale.wav",
    "Ship": "ship.wav",
    "Dolphin": "dolphin.wav",
}

for label, filename in files.items():
    path = folder / filename

    if not path.exists():
        print(f"Missing audio file: {filename}")
        continue

    audio, sr = sf.read(path, dtype="float32")

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    times = np.arange(len(audio)) / sr
    subset = results[results["Recording"] == label]
    flagged = subset[subset["Flagged"] == True]

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(times, audio, linewidth=0.5)

    first_label = True
    for _, row in flagged.iterrows():
        ax.axvspan(
            row["Start (s)"],
            row["End (s)"],
            alpha=0.25,
            label="Flagged window" if first_label else None,
        )
        first_label = False

    ax.set_title(f"{label}: waveform and flagged windows")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    if first_label is False:
        ax.legend()
    ax.grid(True, alpha=0.2)
    fig.tight_layout()

    output = folder / f"{label.lower()}_anomaly_plot.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)

    print(f"Saved: {output}")

print("\nOpen the three PNG images in your SONAR-X folder.")
