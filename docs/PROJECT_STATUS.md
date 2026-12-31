# Biteo — Project Status

## Current phase

**Phase 2 — Dataset Preparation**

## Completed milestones

- Phase 0–1: repo, venv, tensors, preprocessing, EfficientNet-B0 inspection.
- Food-101 downloaded and inspected (`docs/FOOD101.md`).
- Filtered loaders for 12 classes: train/val from official train only; official test kept separate.

## Current functionality

- `ml/src/dataset.py` builds train/val/test DataLoaders and remaps labels to `0..11`.
- Train transforms: random crop + flip. Val/test: resize + center crop. Both use ImageNet normalize.

## Important technical decisions

- Classes: pizza, hamburger, sushi, tacos, ramen, caesar_salad, french_fries, ice_cream, pancakes, waffles, donuts, steak.
- Split sizes: train 7200, val 1800, test 3000.
- Batch shape: `[32, 3, 224, 224]`.
- CPU training later. Dataset stays gitignored.

## Tests performed

- `python ml/src/dataset.py` → train=7200 val=1800 test=3000, batch `(32, 3, 224, 224)`.

## Known limitations

- No CUDA. No Biteo training yet.
- `food-101.tar.gz` (~5 GB) still on disk.

## Next recommended task

Phase 3: replace EfficientNet-B0 classifier head and train on the frozen backbone. Do not start until this loader commit is approved.
