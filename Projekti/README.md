# Deep Learning Lab — WT 2025/2026

**Part 1:** CNN on Iris (LOOCV, 5-fold CV, feature selection, interpretability).  
**Part 2:** Binary classification — Kosovo vs other license plates (CNN, augmentation, evaluation).

---

## Datasets (add manually before running)

- **IRIS dataset:** Provided via Moodle (originally from UCI repository). Place the IRIS data file(s) in `Projekti/IrisDataset/` so Part 1 can load them.
- **Car license plate images (Larxel):** Larxel. (n.d.). *Car license plate detection* [Dataset]. Kaggle. https://www.kaggle.com/datasets — Download and place the images in `Projekti/dataset_kaggle_car_plate/images/` so Part 2 `prepare_data.py` can build `data/train/car_plate/`.

---

## Run with Google Colab + Drive (recommended)

**Part 2** runs reliably this way (avoids TensorFlow issues on macOS).

1. **Upload to Google Drive** (once):
   - Upload the whole project folder **DL2026-EngjellusheRapuca** (then Colab finds it at `MyDrive/DL2026-EngjellusheRapuca/Projekti/part2_license_plate/`), or create `Projekti/part2_license_plate/` in Drive.
   - Put inside: all `.py` files from `part2_license_plate/`, `CarPlates.png`, and either:
     - `car_plate.zip` + `kosovo_plate.zip`, or
     - already prepared `data/train/car_plate/` and `data/train/kosovo_plate/`.

2. **In Colab:**
   - Go to https://colab.research.google.com/ → **File → Upload notebook** → choose `Projekti/part2_license_plate/run_part2_in_colab.ipynb`.
   - Run **first cell** (creates folders).
   - Run **second cell** (mount Drive → authorize when asked → copies files from Drive). Skip any “Choose Files” upload cell.
   - Run **image count** cell (check car_plate and kosovo_plate > 0).
   - Run **training** cell (prepare_data → validate → train → evaluate → show_figure1). Wait until it finishes.
   - Run **download** cell → get `part2_license_plate_outputs.zip`. Unzip into `Projekti/part2_license_plate/` so `outputs/` has the results.

**Part 1** can be run locally (see below) or in Colab if you use `run_part1_in_colab.ipynb`.

---

## Run locally (if TensorFlow works)

**Requirements:** Python 3.8+, `pip install -r requirements.txt`.

**Part 1** (Iris in `Projekti/IrisDataset/`):

```bash
cd DL2026-EngjellusheRapuca
pip install -r requirements.txt
cd Projekti/part1_iris_cnn
python cnn_iris.py
python run_loocv.py
python run_kfold.py
```

Or run all Part 1 scripts at once: `bash run_all_part1.sh` (from `part1_iris_cnn/`).

Outputs: `Projekti/part1_iris_cnn/outputs/`

**Part 2** (from project root):

```bash
cd Projekti/part2_license_plate
python run_from_scratch.py
```

Outputs: `Projekti/part2_license_plate/outputs/`

---

## Optional

- **Part 1:** Run all scripts with `bash run_all_part1.sh` from `part1_iris_cnn/` (cnn_iris.py, run_kfold.py, run_loocv.py).
- **Part 2 step-by-step:** `prepare_data.py` → `validate_images.py` → `train_cnn.py --data_dir data --epochs 30` → `evaluate.py` → `show_figure1.py`
- **Part 2 — two runs (with vs without class weight):** After the default run (outputs in `outputs/`), run `python run_second_training.py` to train without class_weight and save to `outputs_no_weight/`. Then run `python compare_two_runs.py` to generate `outputs/comparison_with_vs_without_balance.md` for the report.
- **Real-world predictions:** `python predict_real_world.py --model_path outputs/best_model.keras --images_dir real_world_images --output outputs/real_world_predictions.txt`
