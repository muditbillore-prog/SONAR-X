import argparse
from pathlib import Path
import torch
from sonar_cnn.model import build_model
from sonar_cnn.spectrogram import wav_to_mel_tensor

LABELS = ["background", "dolphin", "ship", "whale"]


def predict_wav(
    wav_path: str,
    checkpoint_path: str | None = None,
    num_classes: int = 4,
) -> tuple[str, list[float], bool]:
    model = build_model(num_classes=num_classes)
    loaded_checkpoint = False

    if checkpoint_path:
        ckpt_file = Path(checkpoint_path)
        if not ckpt_file.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")
        state = torch.load(ckpt_file, map_location="cpu")
        state_dict = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
        model.load_state_dict(state_dict)
        loaded_checkpoint = True

    model.eval()
    spec = wav_to_mel_tensor(wav_path).unsqueeze(0)
    with torch.no_grad():
        logits = model(spec)
        probs = torch.softmax(logits, dim=1).squeeze(0).tolist()

    pred_idx = int(torch.tensor(probs).argmax().item())
    return LABELS[pred_idx], probs, loaded_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SONAR-X CNN inference on a WAV file.")
    parser.add_argument("wav_path", help="Path to input .wav file")
    parser.add_argument("--checkpoint", default=None, help="Optional path to trained .pt checkpoint")
    args = parser.parse_args()

    label, probs, loaded = predict_wav(args.wav_path, checkpoint_path=args.checkpoint)
    mode = "trained checkpoint" if loaded else "untrained baseline"
    print(f"File: {args.wav_path}")
    print(f"Predicted class ({mode}): {label}")
    print(f"Probabilities: {[round(p, 4) for p in probs]}")


if __name__ == "__main__":
    main()