# Biteo — Project Status

## Current phase

**Phase 0 — Project Setup**

## Completed milestones

- Inspected workspace, Git remote, and local toolchain.
- Confirmed empty GitHub repo at `https://github.com/dnlmorgan/Biteo`.
- Added persistent project instructions and ignore/env templates.
- Created `.venv` with Python 3.12.10.
- Installed CPU PyTorch 2.16.0, Torchvision 0.29.2, NumPy 2.5.5, Pillow 13.0.0, Matplotlib 3.11.2.

## Current functionality

No application features yet. Repository foundation only.

## Important technical decisions

- Use the existing local repo and `origin` remote; do not create a second repository.
- Use `python` 3.12, not `python3` or the broken `py` launcher.
- Isolate Python packages in `.venv`.
- Train on CPU for now: Intel Arc 140V, no CUDA.
- Keep datasets, checkpoints, `.env`, and `.venv` out of Git.
- Build ML inference before FastAPI and Next.js.

## Relevant files

- `AGENTS.md` — project instructions
- `docs/PROJECT_STATUS.md` — session continuity
- `.gitignore`, `.env.example`, `README.md`
- `requirements.txt` — Phase 0/1 Python packages
- `.venv/` — local only, not committed

## Tests performed

- Environment inspection: Python, Node, npm, Git, GPU, GitHub remote.
- `.venv` import check: torch, torchvision, numpy, pillow, matplotlib.
- Sample tensor `torch.zeros(2, 3)` → shape `(2, 3)`, dtype `float32`.
- Confirmed `.venv/` and `.env` are gitignored.

## Known bugs and limitations

- `python3` points at a broken OSGeo4W install.
- `py` launcher points at a missing path.
- Global Python has some packages; Biteo should use `.venv` only.
- No NVIDIA GPU; training will be slower on CPU.

## Next recommended task

Phase 1: PyTorch and computer vision foundations — tensors, image tensors, and a first look at pretrained EfficientNet-B0. Do not download Food-101 yet.
