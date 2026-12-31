# Biteo — Project Status

## Current phase

**Phase 2 — Dataset Preparation**

## Completed milestones

- Phase 0: repo foundation, `.venv`, CPU PyTorch stack.
- Phase 1: tensors, image preprocessing, pretrained EfficientNet-B0 ImageNet inference.
- Phase 2 (partial): Food-101 downloaded and inspected. Usage notes in `docs/FOOD101.md`.

## Current functionality

- Phase 1 lab scripts under `ml/src/`.
- `ml/src/inspect_food101.py` downloads Food-101 into `ml/data/raw/` and prints classes, split sizes, and a sample grid.

## Important technical decisions

- Use `python` 3.12 and `.venv`. Train on CPU for now.
- Keep datasets, checkpoints, `.env`, `.venv`, and `ml/outputs/` out of Git.
- EfficientNet-B0 input: 224×224, ImageNet mean/std.
- Food-101 official split: 75,750 train / 25,250 test. Test split stays untouched.
- Validation, when needed, comes only from the training split.
- Food-101 images are not redistributed; see `docs/FOOD101.md`.

## Relevant files

- `docs/FOOD101.md`
- `ml/src/inspect_food101.py`
- Local only: `ml/data/raw/food-101/`

## Tests performed

- `python ml/src/inspect_food101.py`
- Observed 101 classes, 1,000 images per class folder, train 75,750, test 25,250.

## Known bugs and limitations

- No CUDA GPU.
- Initial Biteo categories are not chosen yet.
- No Food-101 training loaders yet.
- `food-101.tar.gz` (~5 GB) remains beside the extracted folder.

## Next recommended task

Choose 10–15 initial categories from the inspected class list, then build a filtered train/validation/test loader. Do not train yet.
