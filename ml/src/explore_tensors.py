"""Phase 1: inspect tensors and how a color image becomes a PyTorch tensor."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "ml" / "outputs"
SAMPLE_PATH = OUTPUT_DIR / "sample_rgb.png"


def make_sample_image(path: Path) -> Image.Image:
    """Create a tiny RGB image so this lesson does not need Food-101."""
    image = Image.new("RGB", (8, 6), color=(240, 240, 230))
    draw = ImageDraw.Draw(image)
    draw.rectangle((1, 1, 4, 4), fill=(34, 90, 58))
    draw.rectangle((5, 2, 7, 5), fill=(196, 92, 62))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return image


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    scalar = torch.tensor(3.0)
    vector = torch.tensor([1.0, 2.0, 3.0])
    matrix = torch.zeros(2, 3)
    print("=== Tensor ranks ===")
    print(f"scalar  shape={tuple(scalar.shape)}  ndim={scalar.ndim}  dtype={scalar.dtype}")
    print(f"vector  shape={tuple(vector.shape)}  ndim={vector.ndim}  dtype={vector.dtype}")
    print(f"matrix  shape={tuple(matrix.shape)}  ndim={matrix.ndim}  dtype={matrix.dtype}")

    image = make_sample_image(SAMPLE_PATH)
    pixels_hwc = np.array(image)
    print("\n=== Image as a NumPy array (Pillow / HWC) ===")
    print(f"PIL size (W, H) = {image.size}  mode={image.mode}")
    print(f"array shape={pixels_hwc.shape}  dtype={pixels_hwc.dtype}")
    print("shape means [height, width, channels]")
    print(f"top-left pixel RGB = {pixels_hwc[0, 0].tolist()}")
    print(f"green block pixel RGB = {pixels_hwc[2, 2].tolist()}")

    tensor_chw = torch.from_numpy(pixels_hwc).permute(2, 0, 1)
    print("\n=== Same image as a PyTorch tensor (CHW) ===")
    print(f"tensor shape={tuple(tensor_chw.shape)}  dtype={tensor_chw.dtype}")
    print("shape means [channels, height, width]")

    tensor_float = tensor_chw.float() / 255.0
    batch = tensor_float.unsqueeze(0)
    print("\n=== Model-ready batch ===")
    print(f"float tensor shape={tuple(tensor_float.shape)}  dtype={tensor_float.dtype}")
    print(f"value range=({tensor_float.min():.3f}, {tensor_float.max():.3f})")
    print(f"batch shape={tuple(batch.shape)}")
    print("shape means [batch, channels, height, width]")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    axes[0].imshow(pixels_hwc)
    axes[0].set_title("NumPy HWC  [H, W, C]")
    axes[0].axis("off")
    axes[1].imshow(tensor_float.permute(1, 2, 0).numpy())
    axes[1].set_title("Tensor CHW shown as HWC")
    axes[1].axis("off")
    fig.tight_layout()
    plot_path = OUTPUT_DIR / "tensor_image_shapes.png"
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    print(f"\nSaved sample image to {SAMPLE_PATH}")
    print(f"Saved shape comparison plot to {plot_path}")


if __name__ == "__main__":
    main()
