# Biteo — Project Status

## Current phase

**Phase 1 — PyTorch and Computer Vision Foundations**

## Completed milestones

- Phase 0: repo foundation, `.venv`, CPU PyTorch stack, initial commit pushed to GitHub.
- Phase 1 (partial): tensor ranks and image tensor layout (`HWC` → `CHW` → batch `NCHW`).
- Phase 1 (partial): real-image preprocessing — resize to 224×224, `ToTensor`, ImageNet normalization.
- Phase 1 (partial): pretrained EfficientNet-B0 inspection and one ImageNet forward pass.

## Current functionality

- `ml/src/explore_tensors.py` — tensor/image shape lesson.
- `ml/src/preprocess_image.py` — sample photo preprocessing demo.
- `ml/src/inspect_efficientnet.py` — loads ImageNet EfficientNet-B0, prints the classifier head, runs top-5 inference on the sample pizza photo.

## Important technical decisions

- Use the existing local repo and `origin` remote.
- Use `python` 3.12 and `.venv`.
- Train on CPU for now: Intel Arc 140V, no CUDA.
- Keep datasets, checkpoints, `.env`, `.venv`, and `ml/outputs/` out of Git.
- Pillow/NumPy images are `HWC` `uint8`; PyTorch models expect `NCHW` `float32`.
- EfficientNet-B0 expects 224×224 inputs normalized with ImageNet mean/std.
- Start from `EfficientNet_B0_Weights.IMAGENET1K_V1`. Classifier is `Dropout(0.2) + Linear(1280, 1000)`.
- Build ML inference before FastAPI and Next.js.

## Relevant files

- `AGENTS.md`, `docs/PROJECT_STATUS.md`, `README.md`, `requirements.txt`
- `ml/src/explore_tensors.py`
- `ml/src/preprocess_image.py`
- `ml/src/inspect_efficientnet.py`

## Tests performed

- `python ml/src/explore_tensors.py`
- `python ml/src/preprocess_image.py`
- `python ml/src/inspect_efficientnet.py`
- Sample pizza photo: top ImageNet label `pizza` with `p=0.9430`. Logits shape `(1, 1000)`.

## Known bugs and limitations

- `python3` and `py` are unreliable on this machine.
- No CUDA GPU.
- Current predictions are ImageNet labels, not a Biteo/Food-101 model.
- No Food-101 pipeline or Biteo training yet.

## Next recommended task

Phase 1 wrap-up / Phase 2 start: download and inspect Food-101 structure, labels, and sample images. Do not train yet. Choose initial categories only after inspecting the dataset.
