"""Download Food-101 if needed and print its structure, splits, and a few samples."""

from pathlib import Path

import matplotlib.pyplot as plt
from torchvision.datasets import Food101

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "ml" / "data" / "raw"
OUTPUT_DIR = ROOT / "ml" / "outputs"


def main() -> None:
    train = Food101(DATA_ROOT, split="train", download=True)
    test = Food101(DATA_ROOT, split="test", download=False)
    image_root = DATA_ROOT / "food-101" / "images"

    print("=== Food-101 ===")
    print(f"root={image_root}")
    print(f"classes={len(train.classes)}")
    print(f"train images={len(train)}")
    print(f"test images={len(test)}")
    print("classes:")
    for name in train.classes:
        print(f"  {name}")

    folder_counts = sorted(len(list(folder.glob("*.jpg"))) for folder in image_root.iterdir() if folder.is_dir())
    print(f"images per class folder: min={folder_counts[0]} max={folder_counts[-1]}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 4, figsize=(8, 6))
    for axis, class_name in zip(axes.ravel(), train.classes[:12]):
        image_path = next((image_root / class_name).glob("*.jpg"))
        axis.imshow(plt.imread(image_path))
        axis.set_title(class_name, fontsize=8)
        axis.axis("off")
    fig.tight_layout()
    plot_path = OUTPUT_DIR / "food101_samples.png"
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    print(f"saved sample grid to {plot_path}")


if __name__ == "__main__":
    main()
