import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, f1_score
from sonar_cnn.model import build_model
from sonar_cnn.spectrogram import wav_to_mel_tensor

LABELS = ["background", "dolphin", "ship", "whale"]


class SonarFolderDataset(Dataset):
    def __init__(self, root_dir: Path, max_frames: int = 1024) -> None:
        self.samples: list[tuple[Path, int]] = []
        self.max_frames = max_frames

        for idx, label in enumerate(LABELS):
            class_dir = root_dir / label
            if not class_dir.exists():
                continue
            for wav_path in sorted(class_dir.glob("*.wav")):
                self.samples.append((wav_path, idx))

        if not self.samples:
            raise ValueError(f"No .wav files found under {root_dir} matching {LABELS}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        wav_path, label = self.samples[index]
        spec = wav_to_mel_tensor(wav_path)  # (3, 128, T)
        frames = spec.shape[-1]

        if frames < self.max_frames:
            spec = nn.functional.pad(spec, (0, self.max_frames - frames))
        elif frames > self.max_frames:
            spec = spec[:, :, : self.max_frames]

        return spec, label


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []

    for specs, labels in loader:
        specs = specs.to(device)
        preds = model(specs).argmax(dim=1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.tolist())

    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return acc, macro_f1


def train(
    data_dir: Path,
    output_path: Path,
    val_dir: Path | None = None,
    epochs: int = 3,
    batch_size: int = 4,
    lr: float = 1e-3,
) -> None:
    dataset = SonarFolderDataset(data_dir)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    val_loader = None
    if val_dir is not None:
        val_dataset = SonarFolderDataset(val_dir)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    device = torch.device("cpu")
    model = build_model(num_classes=len(LABELS)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    best_f1 = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for specs, labels in loader:
            specs, labels = specs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(specs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * specs.size(0)

        avg_loss = running_loss / len(dataset)

        if val_loader is not None:
            val_acc, val_f1 = evaluate(model, val_loader, device)
            print(
                f"Epoch {epoch}/{epochs} - loss: {avg_loss:.4f} | "
                f"val_acc: {val_acc * 100:.1f}% | val_macro_f1: {val_f1:.4f}"
            )
            if val_f1 > best_f1:
                best_f1 = val_f1
                torch.save({"model_state_dict": model.state_dict(), "labels": LABELS}, output_path)
                print(f"Saved best checkpoint (val_macro_f1={val_f1:.4f}): {output_path}")
        else:
            print(f"Epoch {epoch}/{epochs} - loss: {avg_loss:.4f}")
            if avg_loss < best_loss:
                best_loss = avg_loss
                torch.save({"model_state_dict": model.state_dict(), "labels": LABELS}, output_path)
                print(f"Saved checkpoint: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SONAR-X CNN on labeled WAV folders.")
    parser.add_argument("--data-dir", default="data/train", help="Folder with background/dolphin/ship/whale subfolders")
    parser.add_argument("--val-dir", default=None, help="Optional validation folder for Accuracy/Macro F1")
    parser.add_argument("--output", default="models/sonar_cnn_best.pt", help="Output .pt checkpoint path")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train(
        Path(args.data_dir),
        Path(args.output),
        val_dir=Path(args.val_dir) if args.val_dir else None,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()