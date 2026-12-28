"""Phase 1: inspect pretrained EfficientNet-B0 and run one ImageNet forward pass."""

import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocess_image import (  # noqa: E402
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SAMPLE_PATH,
    download_sample,
)

TOP_K = 5


def count_parameters(module: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def main() -> None:
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    model = efficientnet_b0(weights=weights)
    model.eval()

    print("=== Why EfficientNet-B0 ===")
    print("Pretrained on ImageNet, small enough for CPU, strong baseline for transfer learning.")

    print("\n=== Architecture pieces ===")
    print(model.features.__class__.__name__, "-> convolutional feature extractor")
    print(model.avgpool.__class__.__name__, "-> compress each feature map to one number")
    print("classifier:")
    print(model.classifier)
    print(f"total parameters: {count_parameters(model):,}")
    print(f"classifier parameters: {count_parameters(model.classifier):,}")

    download_sample(SAMPLE_PATH)
    image = Image.open(SAMPLE_PATH).convert("RGB")
    preprocess = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    batch = preprocess(image).unsqueeze(0)
    print("\n=== Forward pass ===")
    print(f"input batch shape={tuple(batch.shape)}")

    with torch.no_grad():
        logits = model(batch)
        probabilities = torch.softmax(logits, dim=1)

    print(f"logits shape={tuple(logits.shape)}  # [batch, 1000 ImageNet classes]")
    print(f"probability sum={probabilities.sum().item():.4f}")

    top_probs, top_indices = probabilities[0].topk(TOP_K)
    categories = weights.meta["categories"]
    print(f"\n=== Top {TOP_K} ImageNet predictions ===")
    for rank, (probability, index) in enumerate(zip(top_probs, top_indices), start=1):
        class_id = int(index)
        print(f"{rank}. {categories[class_id]:<20}  p={float(probability):.4f}  class_id={class_id}")

    print("\nThese are ImageNet labels, not Biteo food classes.")
    print("Later we will replace the classifier head and train it on Food-101.")


if __name__ == "__main__":
    main()
