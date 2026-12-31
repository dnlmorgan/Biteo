"""Train the Biteo classifier head on frozen EfficientNet-B0 features."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import SELECTED_CLASSES, build_loaders
from model import build_model, count_trainable

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = ROOT / "ml" / "checkpoints"
OUTPUT_DIR = ROOT / "ml" / "outputs"

EPOCHS = 3
LEARNING_RATE = 1e-3


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        if training:
            optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        if training:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def main() -> None:
    train_loader, val_loader, _ = build_loaders()
    model = build_model(num_classes=len(SELECTED_CLASSES), freeze_backbone=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=LEARNING_RATE,
    )

    print(f"trainable parameters: {count_trainable(model):,}")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer)
        with torch.no_grad():
            val_loss, val_acc = run_epoch(model, val_loader, criterion)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        print(
            f"epoch {epoch}/{EPOCHS}  "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "classes": SELECTED_CLASSES,
                    "val_acc": val_acc,
                    "epoch": epoch,
                },
                CHECKPOINT_DIR / "biteo_efficientnet_b0.pt",
            )

    (ROOT / "ml" / "class_map.json").write_text(json.dumps(SELECTED_CLASSES, indent=2))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    axes[0].plot(history["train_loss"], label="train")
    axes[0].plot(history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[1].plot(history["train_acc"], label="train")
    axes[1].plot(history["val_acc"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "train_history.png", dpi=120)
    plt.close(fig)
    print(f"best val_acc={best_val_acc:.4f}")


if __name__ == "__main__":
    main()
