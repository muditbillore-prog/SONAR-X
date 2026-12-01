
import soundfile as sf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

audio, sr = sf.read("background.wav")

if audio.ndim == 2:
    audio = audio.mean(axis=1)

times = np.arange(len(audio)) / sr
flags = pd.read_csv("holdout_flagged_windows.csv")

plt.figure(figsize=(12, 4))
plt.plot(times, audio, linewidth=0.5)

for t in flags["start_sec"]:
    plt.axvspan(t, t + 0.1, alpha=0.25)

plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("SONAR-X: Background Waveform and Flagged Windows")
plt.xlim(0, times[-1])
plt.tight_layout()
plt.savefig("holdout_waveform.png", dpi=150)
plt.show()

print("Saved: holdout_waveform.png")
