#!/usr/bin/env bash
# Regenerate all Part 1 outputs: cnn_iris.py, run_loocv.py, run_kfold.py
# Run from part1_iris_cnn/:  bash run_all_part1.sh
# Note: cnn_iris.py ~2–5 min; run_kfold.py ~1–2 min; run_loocv.py ~5–15 min (150 trainings).

set -e
cd "$(dirname "$0")"

echo "=== 1/3 Running cnn_iris.py (hyperparameter comparison, EarlyStopping, part1_hyperparameter_table.txt) ==="
python cnn_iris.py

echo ""
echo "=== 2/3 Running run_kfold.py (5-fold CV) ==="
python run_kfold.py

echo ""
echo "=== 3/3 Running run_loocv.py (150-fold LOOCV; this takes several minutes) ==="
python run_loocv.py

echo ""
echo "Done. Outputs in: $(pwd)/outputs/"
ls -la outputs/
