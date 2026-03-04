"""
Part 2: Evaluate trained model. Saves all results as figures (no terminal metrics):
  - confusion_matrix.png
  - performance_metrics.png (accuracy, precision, recall, F1 per class as graph).
"""
import os
_script_dir = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(_script_dir, ".mpl_cache"), exist_ok=True)
os.environ["MPLCONFIGDIR"] = os.path.join(_script_dir, ".mpl_cache")
os.environ["MPLBACKEND"] = "Agg"
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras
from sklearn.metrics import confusion_matrix, classification_report

from data_loader import create_generators, IMG_SIZE, BATCH_SIZE


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, default="outputs/best_model.keras")
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--output_dir", type=str, default="outputs")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    model = keras.models.load_model(args.model_path)
    train_gen, val_gen, class_indices, _ = create_generators(args.data_dir, batch_size=BATCH_SIZE)
    class_names = list(class_indices.keys())

    val_gen.reset()
    y_true = val_gen.classes
    y_pred = np.argmax(model.predict(val_gen, verbose=1), axis=1)

    acc = np.mean(y_true == y_pred)
    n_val = len(y_true)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    report_str = classification_report(y_true, y_pred, target_names=class_names)

    with open(os.path.join(args.output_dir, "classification_report.txt"), "w") as f:
        f.write("Classification report (validation set)\n")
        f.write("Total validation samples: %d\n" % n_val)
        f.write("Sum of confusion matrix: %d\n\n" % cm.sum())
        f.write(report_str)
    print(report_str)

    # 1) Confusion matrix figure
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (validation set)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "confusion_matrix.png"), dpi=150)
    plt.close()

    # 2) Performance metrics figure: accuracy + precision/recall/F1 per class (bar chart)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: overall accuracy
    ax0 = axes[0]
    ax0.text(0.5, 0.6, f"Validation accuracy\n{acc:.1%}", fontsize=18, ha="center", va="center")
    ax0.text(0.5, 0.35, f"Correct: {int(np.sum(y_true == y_pred))} / {len(y_true)}", fontsize=12, ha="center", va="center")
    ax0.set_xlim(0, 1)
    ax0.set_ylim(0, 1)
    ax0.axis("off")
    ax0.set_title("Overall accuracy")

    # Right: precision, recall, F1 per class (bars)
    ax1 = axes[1]
    metrics = ["precision", "recall", "f1-score"]
    x = np.arange(len(class_names))
    width = 0.25
    for i, m in enumerate(metrics):
        vals = [report[c][m] for c in class_names]
        ax1.bar(x + i * width, vals, width, label=m)
    ax1.set_xticks(x + width)
    ax1.set_xticklabels(class_names, rotation=15, ha="right")
    ax1.set_ylabel("Score")
    ax1.set_ylim(0, 1.05)
    ax1.legend(loc="upper right", fontsize=9)
    ax1.set_title("Per-class metrics (validation set)")
    ax1.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "performance_metrics.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
