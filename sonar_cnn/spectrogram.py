import soundfile as sf
import torch
import torchaudio


def wav_to_mel_tensor(
    wav_path,
    sample_rate: int = 16000,
    n_mels: int = 128,
    normalize: bool = True,
) -> torch.Tensor:
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    wav = torch.from_numpy(audio).transpose(0, 1)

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

    if normalize:
        mean = mel_db.mean()
        std = mel_db.std().clamp_min(1e-6)
        mel_db = (mel_db - mean) / std

    return mel_db.repeat(3, 1, 1)