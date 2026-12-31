# Food-101

Source: [ETH Zurich Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)

Citation: Bossard, Guillaumin, and Van Gool, “Food-101 – Mining Discriminative Components with Random Forests,” ECCV 2014.

## What it contains

- 101 food categories
- 1,000 images per category (about 101,000 total)
- Official split: 750 train images and 250 manually reviewed test images per class
- Training images were left noisy on purpose (wrong labels and strong color filters)
- Images were resized so the longest side is at most 512 pixels

Torchvision stores the official split in `meta/train.json` and `meta/test.json`. Biteo must keep that test split untouched. A validation set, if we need one, comes only from the training images.

## Usage restrictions

Images come from Foodspotting and are not owned by ETH Zurich. The dataset card states that any use beyond scientific fair use must be negotiated with the picture owners under the Foodspotting terms.

For this learning project:

- Keep the images local. Do not commit them.
- Cite the paper in the README when the model is documented.
- Do not claim the photos are ours, and do not redistribute the dataset.

## Local path

Downloaded by `ml/src/inspect_food101.py` into `ml/data/raw/food-101/`, which is gitignored.
