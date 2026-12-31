"""Filtered Food-101 loaders for Biteo's first class set."""

from collections import defaultdict
from pathlib import Path
import random

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import Food101

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "ml" / "data" / "raw"
OUTPUT_DIR = ROOT / "ml" / "outputs"

SELECTED_CLASSES = [
    "pizza",
    "hamburger",
    "sushi",
    "tacos",
    "ramen",
    "caesar_salad",
    "french_fries",
    "ice_cream",
    "pancakes",
    "waffles",
    "donuts",
    "steak",
]

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
BATCH_SIZE = 32
VAL_RATIO = 0.2
SEED = 42


class RemappedSubset(Dataset):
    def __init__(self, base: Food101, indices: list[int], old_to_new: dict[int, int], transform):
        self.base = base
        self.indices = indices
        self.old_to_new = old_to_new
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        image, old_label = self.base[self.indices[index]]
        return self.transform(image), self.old_to_new[old_label]


def train_transform():
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def eval_transform():
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def selected_indices(dataset: Food101, class_names: list[str]) -> tuple[list[int], dict[int, int]]:
    missing = [name for name in class_names if name not in dataset.class_to_idx]
    if missing:
        raise ValueError(f"Unknown Food-101 classes: {missing}")
    old_to_new = {dataset.class_to_idx[name]: new for new, name in enumerate(class_names)}
    indices = [i for i, label in enumerate(dataset._labels) if label in old_to_new]
    return indices, old_to_new


def split_train_val(dataset: Food101, indices: list[int], old_to_new: dict[int, int]):
    by_class: dict[int, list[int]] = defaultdict(list)
    for index in indices:
        by_class[old_to_new[dataset._labels[index]]].append(index)

    rng = random.Random(SEED)
    train_indices, val_indices = [], []
    for class_indices in by_class.values():
        rng.shuffle(class_indices)
        n_val = int(len(class_indices) * VAL_RATIO)
        val_indices.extend(class_indices[:n_val])
        train_indices.extend(class_indices[n_val:])
    return train_indices, val_indices


def build_datasets():
    raw_train = Food101(DATA_ROOT, split="train", download=False)
    raw_test = Food101(DATA_ROOT, split="test", download=False)
    train_indices, old_to_new = selected_indices(raw_train, SELECTED_CLASSES)
    test_indices, _ = selected_indices(raw_test, SELECTED_CLASSES)
    train_indices, val_indices = split_train_val(raw_train, train_indices, old_to_new)

    train_ds = RemappedSubset(raw_train, train_indices, old_to_new, train_transform())
    val_ds = RemappedSubset(raw_train, val_indices, old_to_new, eval_transform())
    test_ds = RemappedSubset(raw_test, test_indices, old_to_new, eval_transform())
    return train_ds, val_ds, test_ds


def build_loaders():
    train_ds, val_ds, test_ds = build_datasets()
    loader_args = {"batch_size": BATCH_SIZE, "num_workers": 0}
    train_loader = DataLoader(train_ds, shuffle=True, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_args)
    return train_loader, val_loader, test_loader


def denormalize(batch: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (batch * std + mean).clamp(0, 1)


def main() -> None:
    train_loader, val_loader, test_loader = build_loaders()
    print(f"classes={SELECTED_CLASSES}")
    print(f"train={len(train_loader.dataset)} val={len(val_loader.dataset)} test={len(test_loader.dataset)}")

    images, labels = next(iter(train_loader))
    print(f"batch images={tuple(images.shape)} labels={tuple(labels.shape)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    shown = denormalize(images[:12])
    fig, axes = plt.subplots(3, 4, figsize=(8, 6))
    for axis, image, label in zip(axes.ravel(), shown, labels[:12]):
        axis.imshow(image.permute(1, 2, 0).numpy())
        axis.set_title(SELECTED_CLASSES[int(label)], fontsize=8)
        axis.axis("off")
    fig.tight_layout()
    plot_path = OUTPUT_DIR / "train_batch.png"
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    print(f"saved {plot_path}")


if __name__ == "__main__":
    main()
