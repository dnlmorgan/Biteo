# Biteo — Project Status

## Current phase

**Phase 1 — PyTorch and Computer Vision Foundations**

## Completed milestones

- Phase 0: repo foundation, `.venv`, CPU PyTorch stack, initial commit pushed to GitHub.
- Phase 1 (partial): tensor ranks and image tensor layout (`HWC` → `CHW` → batch `NCHW`).

## Current functionality

- `ml/src/explore_tensors.py` creates a tiny RGB sample, prints tensor/image shapes, and saves a comparison plot under `ml/outputs/` (gitignored).

## Important technical decisions

- Use the existing local repo and `origin` remote.
- Use `python` 3.12 and `.venv`.
- Train on CPU for now: Intel Arc 140V, no CUDA.
- Keep datasets, checkpoints, `.env`, `.venv`, and `ml/outputs/` out of Git.
- Pillow/NumPy images are `HWC` `uint8`; PyTorch models expect `NCHW` `float32`.
- Build ML inference before FastAPI and Next.js.

## Relevant files

- `AGENTS.md`, `docs/PROJECT_STATUS.md`, `README.md`, `requirements.txt`
- `ml/src/explore_tensors.py`

## Tests performed

- `python ml/src/explore_tensors.py`
- Observed shapes: image `(6, 8, 3)`, CHW `(3, 6, 8)`, batch `(1, 3, 6, 8)`

## Known bugs and limitations

- `python3` and `py` are unreliable on this machine.
- No CUDA GPU.
- No real food images or model inference yet.

## Next recommended task

Load a real image, apply basic preprocessing (resize, tensor conversion, normalization), and visualize the result. Still no Food-101 download and no EfficientNet training.
