# Biteo — Project Status

## Current phase

**Phase 3 — Model Training**

## Completed milestones

- Phases 0–2: setup, foundations, Food-101 loaders for 12 classes.
- Phase 3 (partial): replaced EfficientNet-B0 head and trained the frozen backbone for 3 epochs.

## Current functionality

- `ml/src/model.py` — EfficientNet-B0 with `Linear(1280, 12)`, backbone frozen.
- `ml/src/train.py` — train/val loops, checkpoint, history plot.

## Results (this run only)

- Trainable params: 15,372
- Epoch 3: train_acc=0.7031, val_acc=0.7867
- Checkpoint: `ml/checkpoints/biteo_efficientnet_b0.pt` (gitignored)

## Next recommended task

Evaluate on the official test split: accuracy, precision, recall, F1, confusion matrix. Do not invent numbers.
