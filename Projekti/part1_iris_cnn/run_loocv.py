"""
Leave-One-Out Cross-Validation for the best CNN config (assignment Section 3.1).
Trains the CNN 150 times (one fold per sample). Fixed seed=42 for reproducibility.
"""
import os
import sys
import random
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from load_iris_data import load_iris, get_dataset_stats
from cnn_iris import reshape_for_cnn, run_loocv
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    random.seed(42)
    np.random.seed(42)
    import tensorflow as tf
    tf.random.set_seed(42)

    X, y, _, class_names = load_iris()
    n_total, _ = get_dataset_stats()
    print("Total samples in dataset:", X.shape[0], "(expected 150)")
    X_cnn = reshape_for_cnn(X)
    best_config = {
        "conv_filters": (8, 16),
        "kernel_size": (2, 2),
        "padding": "same",
        "strides": (1, 1),
        "use_maxpool": True,
        "activation": "relu",
        "dense_units": 16,
    }
    print("Running LOOCV (%d folds, seed=42)..." % X.shape[0])
    acc, y_true, y_pred = run_loocv(X_cnn, y, class_names, best_config, epochs=50, batch_size=8, seed=42)
    n = len(y_true)
    n_mis = int((y_true != y_pred).sum())
    print("Number of predictions:", n)
    print("Misclassified:", n_mis)
    print("LOOCV accuracy:", acc)
    print("Error rate:", n_mis / n)
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion matrix:\n", cm)
    out_dir = os.path.join(os.path.dirname(__file__), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "loocv_result.txt"), "w") as f:
        f.write(f"LOOCV accuracy={acc:.6f}\nerror_rate={n_mis/n:.6f}\nmisclassified={n_mis} total={n}\n")
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("LOOCV Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "part1_loocv_confusion_matrix.png"), dpi=150)
    plt.close()
    print("Saved LOOCV confusion matrix to outputs/")

if __name__ == "__main__":
    main()
