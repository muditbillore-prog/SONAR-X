from pathlib import Path
import numpy as np
import soundfile as sf

INPUT_FILE = Path("Quiet-AWI-Van-Opzeeland-02-quiet-ocean-clip.mp3")
OUTPUT_FILE = Path("background.wav")


def load_audio_mono(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if path.suffix.lower() != ".mp3":
        audio, sample_rate = sf.read(path, always_2d=False)
    else:
        try:
            import librosa
        except ImportError as exc:
            raise ImportError(
                "MP3 decoding requires optional package librosa; provide a WAV/FLAC file or install librosa."
            ) from exc
        audio, sample_rate = librosa.load(path, sr=None, mono=True)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    return np.asarray(audio, dtype=np.float32), int(sample_rate)


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")
    audio, sample_rate = load_audio_mono(INPUT_FILE)
    sf.write(OUTPUT_FILE, audio, sample_rate, subtype="PCM_16")
    print("Conversion successful!")
    print(f"Sample rate: {sample_rate} Hz")
    print(f"Duration: {len(audio) / sample_rate:.2f} seconds")
    print(f"Saved as: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
