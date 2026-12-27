# Biteo — Agent Instructions

Persistent source of truth for the Biteo project. Read this file and `docs/PROJECT_STATUS.md` before starting any development task. Inspect Git status and relevant code; do not assume prior work is complete.

## 1. Project overview

Biteo is an AI-powered food recognition and nutrition companion. Users upload or capture food photos; a custom PyTorch classifier predicts a food category; USDA FoodData Central supplies nutrition records; the user confirms the entry and serving size; Biteo estimates calories and macros and can later save meals and show analytics.

This is a usable product and a learning project. Teach concepts, implement incrementally, and keep the code understandable.

## 2. Product objectives

1. Upload food images and capture from a webcam.
2. Recognize food with a PyTorch classifier and show category plus confidence.
3. Retrieve USDA FoodData Central entries and let the user pick the right one.
4. Adjust serving size and calculate estimated calories and macronutrients.
5. Save meal history and view daily/historical analytics.

Do not claim exact nutrition from a photograph. Distinguish model predictions, database values, user-confirmed information, and estimates.

## 3. Technology stack

| Area | Stack |
|---|---|
| ML | Python, PyTorch, Torchvision, EfficientNet-B0, NumPy, Matplotlib, scikit-learn |
| Vision | OpenCV (`cv2`), Pillow |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | Next.js, React, TypeScript, Tailwind CSS, Lucide |
| Data | Food-101, USDA FoodData Central API |
| Tooling | Git, GitHub, venv, environment variables |

Prefer stable, documented dependencies. Explain new major packages before adding them. Do not install unused packages.

On this machine, use `python` (3.12), not `python3` or `py`. Activate the project venv before Python work.

## 4. Architecture guidelines

Introduce directories only when a phase needs them. Target layout:

```
Biteo/
  AGENTS.md
  README.md
  .gitignore
  .env.example
  docs/
  ml/
  backend/
  frontend/
```

- `ml/` owns dataset prep, training, evaluation, and the inference contract (weights, class map, preprocessing).
- `backend/` loads that contract at startup and talks to USDA. Never expose the USDA API key to the frontend.
- `frontend/` is built after core inference works.
- Training and inference must share the same preprocessing and class mappings.

Keep architecture simple. Avoid unnecessary abstraction.

## 5. ML implementation guidelines

- Start with Food-101 and about 10–15 categories chosen after inspecting the dataset.
- Respect the official test split. No leakage between train, validation, and test.
- Design the pipeline so categories can be added later without rewriting the app.
- Use pretrained EfficientNet-B0 and transfer learning, not training from scratch.
- Initial strategy: freeze feature layers, train a new classification head, evaluate, then optionally unfreeze and fine-tune.
- Implement real training: loaders, loss, optimizer, train/val loops, checkpoints, history plots.
- Evaluate with accuracy, precision, recall, F1, confusion matrix, and per-class metrics on held-out data.
- Never invent performance numbers.
- Save weights, class mappings, model config, and preprocessing config.
- Do not hide the ML path behind a black-box API.

## 6. OpenCV requirements

OpenCV must do meaningful work: load, resize, crop, color convert, webcam frames, preprocess, visualize, later video frame sampling.

- OpenCV uses BGR; pretrained PyTorch models expect RGB. Convert explicitly and keep training/inference consistent.
- Webcam: `cv2.VideoCapture()`, capture on demand, do not run inference on every frame, always release the camera.
- The first model is a classifier. Do not draw fake bounding boxes or claim multi-object detection.

## 7. Coding conventions

- Clean, readable code. No giant files, duplicated logic, hardcoded secrets, or unexplained magic numbers.
- No fake model predictions.
- Handle missing nutrients, bad uploads, and API failures with clear errors.
- TypeScript on the frontend; type hints where they help in Python.
- Match existing style when editing files.

## 8. Testing expectations

Add tests incrementally:

- Preprocessing
- Model inference
- Nutrition calculations
- Backend API
- Frontend components where useful

If tests fail, explain the problem before recommending a commit.

## 9. Git and commit conventions

- Remote: `https://github.com/dnlmorgan/Biteo` — do not create another repository.
- Do not overwrite, reset, force-push, or delete existing work.
- Conventional commits, one logical unit at a time.
- Never commit secrets, venvs, datasets, or large checkpoints unless explicitly intended.
- **Never commit without explicit user approval.**
- After a task: explain changes, test, inspect the diff, check for secrets/artifacts, suggest a message, and wait.

## 10. Teaching and mentorship workflow

Work as a senior engineer and mentor, not an autonomous code generator.

1. Explain the task, why it exists, and the concepts involved.
2. Plan the files to create or change.
3. Implement one focused task.
4. Walk through important code, shapes, and decisions.
5. Give exact test commands and expected results.
6. Ask one or two understanding questions.
7. Review the Git diff and suggest a commit message; wait for approval.
8. Update `docs/PROJECT_STATUS.md` at meaningful milestones.
9. Wait for confirmation before the next major task.

Do not implement the whole app in one go. Do not jump phases. Prefer understanding over speed.

## 11. Development roadmap

| Phase | Focus |
|---|---|
| 0 | Setup: Git, docs, venv, ignore rules |
| 1 | PyTorch and vision foundations |
| 2 | Food-101 dataset pipeline |
| 3 | EfficientNet training and evaluation |
| 4 | OpenCV inference and webcam |
| 5 | FastAPI backend and USDA |
| 6 | Next.js frontend MVP |
| 7 | Persistence and analytics |
| 8 | Testing and portfolio polish |

Follow phases in order. Future ideas (segmentation, portion estimation, quantization) wait until the MVP works.

## 12. Project constraints

- Do not download the full dataset or train until the relevant phase.
- Do not build the frontend before the inference pipeline works.
- Store secrets in environment variables; never commit `.env`.
- Document Food-101 usage restrictions when the dataset is introduced.
- Keep `AGENTS.md` current when architecture or conventions change. Do not silently overwrite instructions. If instructions conflict, explain the conflict first.
- Add scoped files such as `ml/AGENTS.md` only when the project is large enough to need them.
