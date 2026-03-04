# Part 2: License Plate Classification

**Task:** Binary image classification — **Class 1:** Kosovo license plates (`kosovo_plate`), **Class 2:** other license plates from a public Kaggle dataset (`car_plate`). Goal: train a CNN to distinguish plate types and evaluate on a held-out set; optionally run inference on real-world captured images.

---

## Table of contents

- [What this project does](#what-this-project-does)
- [Prerequisites](#prerequisites)
- [Project structure](#project-structure)
- [How to run](#how-to-run)
- [Dataset](#dataset)

---

## What this project does

1. **Prepare data** — Build `data/train/car_plate/` and `data/train/kosovo_plate/` from Kaggle + Kosovo sources.
2. **Train** — CNN training with validation split; best model and training curves saved.
3. **Evaluate** — Validation accuracy, precision, recall, F1, confusion matrix.
4. **Deploy** — Run the trained model on images in `real_world_images/` (e.g. your own Kosovo plate photos).

Figure 1 (Car Plates): run `show_figure1.py` → `outputs/Figure1_CarPlates.png`.

---

## Prerequisites

- Python 3.8+
- Install dependencies from the **repository root**:

```bash
cd DL2026-EngjellusheRapuca
pip install -r requirements.txt
```

From **this folder** (`part2_license_plate/`), use:

```bash
pip install -r ../../requirements.txt
```

---

## Project structure

```
part2_license_plate/
├── data/
│   └── train/
│       ├── car_plate/      # Kaggle / other plates
│       └── kosovo_plate/  # Kosovo plate images
├── real_world_images/     # Your captured images for deployment
├── outputs/               # best_model.keras, confusion_matrix.png, training_curves.png, etc.
├── data_loader.py         # Load data, augmentation
├── model_cnn.py            # CNN definition
├── train_cnn.py           # Training script
├── evaluate.py            # Validation metrics and confusion matrix
├── predict_real_world.py  # Inference on real_world_images/
├── prepare_data.py        # Build data/train from Kaggle + Kosovo sources
├── show_figure1.py        # Copy Figure 1 to outputs/
└── README_PART2.md        # This file
```

---

## How to run

**Detailed run instructions (local + Google Colab / Drive, TensorFlow):** see the main **[README.md](../../README.md)** at the project root (sections "Part 2", "A) Run locally", "B) Run in Google Colab").

---

## Dataset

- **Class `car_plate`:** General license plate images (e.g. from Kaggle). Place in `data/train/car_plate/`.
- **Class `kosovo_plate`:** Kosovo license plate images, manually collected and annotated. Place in `data/train/kosovo_plate/`.
- **Folder names = class labels.** Data augmentation (rotation, shift, shear, zoom, flip, brightness) is applied in `data_loader.py` during training.
- **HEIC (iPhone):** If you add `.heic` files under `data/train/kosovo_plate/`, run `python convert_heic_in_train.py` once to convert to PNG. For `real_world_images/`, HEIC is supported by `predict_real_world.py` if `pillow-heif` is installed.
