import argparse
import torch
from sonar_cnn.model import build_model
from sonar_cnn.spectrogram import wav_to_mel_tensor

LABELS = ["background", "dolphin", "ship", "whale"]


def predict_wav(wav_path: str, num_classes: int = 4) -> tuple[str, list[float]]:
    model = build_model(num_classes=num_classes)
    model.eval()

    spec = wav_to_mel_tensor(wav_path).unsqueeze(0)
    with torch.no_grad():
        logits = model(spec)
        probs = torch.softmax(logits, dim=1).squeeze(0).tolist()

    pred_idx = int(torch.tensor(probs).argmax().item())
    return LABELS[pred_idx], probs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SONAR-X CNN forward check on a WAV file.")
    parser.add_argument("wav_path", help="Path to input .wav file")
    args = parser.parse_args()

    label, probs = predict_wav(args.wav_path)
    print(f"File: {args.wav_path}")
    print(f"Predicted class (untrained baseline): {label}")
    print(f"Probabilities: {[round(p, 4) for p in probs]}")


if __name__ == "__main__":
    main()