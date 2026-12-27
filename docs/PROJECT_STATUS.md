# Biteo — Project Status

## Current phase

**Phase 1 — PyTorch and Computer Vision Foundations**

## Completed milestones

- Phase 0: repo foundation, `.venv`, CPU PyTorch stack, initial commit pushed to GitHub.
- Phase 1 (partial): tensor ranks and image tensor layout (`HWC` → `CHW` → batch `NCHW`).
- Phase 1 (partial): real-image preprocessing — resize to 224×224, `ToTensor`, ImageNet normalization.

## Current functionality

- `ml/src/explore_tensors.py` — tensor/image shape lesson.
- `ml/src/preprocess_image.py` — downloads one sample food photo, preprocesses it, saves a plot under `ml/outputs/` (gitignored).

## Important technical decisions

- Use the existing local repo and `origin` remote.
- Use `python` 3.12 and `.venv`.
- Train on CPU for now: Intel Arc 140V, no CUDA.
- Keep datasets, checkpoints, `.env`, `.venv`, and `ml/outputs/` out of Git.
- Pillow/NumPy images are `HWC` `uint8`; PyTorch models expect `NCHW` `float32`.
- EfficientNet-B0 expects 224×224 inputs normalized with ImageNet mean/std.
- Build ML inference before FastAPI and Next.js.

## Relevant files

- `AGENTS.md`, `docs/PROJECT_STATUS.md`, `README.md`, `requirements.txt`
- `ml/src/explore_tensors.py`
- `ml/src/preprocess_image.py`

## Tests performed

- `python ml/src/explore_tensors.py`
- `python ml/src/preprocess_image.py`
- Observed batch shape `(1, 3, 224, 224)`; normalized range about `(-2.08, 2.62)`

## Known bugs and limitations

- `python3` and `py` are unreliable on this machine.
- No CUDA GPU.
- No Food-101 pipeline or model inference yet.

## Next recommended task

Inspect a pretrained EfficientNet-B0: architecture, classifier head, and a first ImageNet forward pass on the preprocessed sample. Still no Food-101 download and no Biteo training.
