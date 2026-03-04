"""
M-fold Stratified Cross-Validation (Section 3.1).
Trains 5 times (each fold left out once). Fixed seed=42 for reproducibility.
"""
import os
import sys
import random
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from load_iris_data import load_iris, get_dataset_stats
from cnn_iris import reshape_for_cnn, run_kfold
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

N_SPLITS = 5


def main():
    random.seed(42)
    np.random.seed(42)
    import tensorflow as tf
    tf.random.set_seed(42)

    X, y, _, class_names = load_iris()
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
    print("Running %d-fold stratified cross-validation (seed=42)..." % N_SPLITS)
    acc, y_true, y_pred = run_kfold(X_cnn, y, class_names, best_config, n_splits=N_SPLITS, epochs=50, batch_size=8, seed=42)
    n = len(y_true)
    n_mis = int((y_true != y_pred).sum())
    print("Number of predictions:", n)
    print("Misclassified:", n_mis)
    print("%d-fold accuracy: %.4f" % (N_SPLITS, acc))
    print("Error rate: %.4f" % (n_mis / n))
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion matrix:\n", cm)
    out_dir = os.path.join(os.path.dirname(__file__), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "kfold_result.txt"), "w") as f:
        f.write(f"n_splits={N_SPLITS}\naccuracy={acc:.6f}\nerror_rate={n_mis/n:.6f}\nmisclassified={n_mis} total={n}\n")
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(f"{N_SPLITS}-fold CV Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "part1_kfold_confusion_matrix.png"), dpi=150)
    plt.close()
    print("Saved kfold_result.txt and part1_kfold_confusion_matrix.png to outputs/")


if __name__ == "__main__":
    main()
