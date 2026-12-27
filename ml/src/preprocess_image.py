"""Phase 1: load a real image and apply model-style preprocessing."""

from pathlib import Path
from urllib.request import Request, urlopen

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "ml" / "outputs"
SAMPLE_PATH = OUTPUT_DIR / "sample_food.jpg"

# One public sample photo so this lesson does not need Food-101.
SAMPLE_URL = (
    "https://upload.wikimedia.org/wikipedia/commons/thumb/"
    "a/a3/Eq_it-na_pizza-margherita_sep2005_sml.jpg/"
    "500px-Eq_it-na_pizza-margherita_sep2005_sml.jpg"
)

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def download_sample(path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(SAMPLE_URL, headers={"User-Agent": "BiteoLearning/0.1"})
    with urlopen(request, timeout=30) as response:
        path.write_bytes(response.read())


def denormalize(tensor_chw: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return tensor_chw * std + mean


def main() -> None:
    download_sample(SAMPLE_PATH)
    image = Image.open(SAMPLE_PATH).convert("RGB")
    print("=== Original image ===")
    print(f"PIL size (W, H) = {image.size}  mode={image.mode}")

    resize = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
    to_tensor = transforms.ToTensor()
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    resized = resize(image)
    tensor = to_tensor(resized)
    normalized = normalize(tensor)
    batch = normalized.unsqueeze(0)

    print("\n=== After preprocessing ===")
    print(f"resized PIL size (W, H) = {resized.size}")
    print(f"ToTensor shape={tuple(tensor.shape)}  dtype={tensor.dtype}")
    print(f"ToTensor range=({tensor.min():.3f}, {tensor.max():.3f})")
    print(f"normalized shape={tuple(normalized.shape)}  dtype={normalized.dtype}")
    print(f"normalized range=({normalized.min():.3f}, {normalized.max():.3f})")
    print(f"batch shape={tuple(batch.shape)}")

    restored = denormalize(normalized).clamp(0, 1)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    axes[0].imshow(image)
    axes[0].set_title(f"Original {image.size[0]}x{image.size[1]}")
    axes[1].imshow(resized)
    axes[1].set_title(f"Resized {IMAGE_SIZE}x{IMAGE_SIZE}")
    axes[2].imshow(restored.permute(1, 2, 0).numpy())
    axes[2].set_title("Normalized, then restored")
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()
    plot_path = OUTPUT_DIR / "preprocess_steps.png"
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    print(f"\nSaved plot to {plot_path}")


if __name__ == "__main__":
    main()
