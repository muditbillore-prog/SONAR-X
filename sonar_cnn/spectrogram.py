
from pathlib import Path
import torch
import torchaudio


def wav_to_mel_tensor(wav_path: str | Path, sample_rate: int = 16000, n_mels: int = 128) -> torch.Tensor:
    wav, sr = torchaudio.load(str(wav_path))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != sample_rate:
        wav = torchaudio.functional.resample(wav, sr, sample_rate)

    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=1024,
        hop_length=256,
        n_mels=n_mels,
    )(wav)
    mel_db = torchaudio.transforms.AmplitudeToDB()(mel)
    return mel_db.repeat(3, 1, 1)
