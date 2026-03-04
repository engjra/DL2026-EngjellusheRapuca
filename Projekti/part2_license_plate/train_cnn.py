"""
Part 2: Train CNN for license plate type classification (Kosovo vs. other plates).
Saves best model and plots training/validation accuracy and loss.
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
from tensorflow import keras

from data_loader import create_generators, IMG_SIZE, BATCH_SIZE
from model_cnn import build_cnn, build_cnn_small


def parse_args():
    p = argparse.ArgumentParser(description="Train Part 2 CNN")
    p.add_argument("--data_dir", type=str, default="data", help="Path to data (with train/ subdir)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    p.add_argument("--model", type=str, default="default", choices=["default", "small"])
    p.add_argument("--output_dir", type=str, default="outputs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_class_weight", action="store_true", help="Disable class_weight (for comparison: run with and without when imbalance > 2:1)")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("Creating data generators...")
    train_gen, val_gen, class_indices, stats = create_generators(
        args.data_dir, batch_size=args.batch_size, seed=args.seed
    )
    num_classes = len(class_indices)
    class_names = list(class_indices.keys())
    class_weight = None if args.no_class_weight else stats.get("class_weight")
    if class_weight is not None:
        print("Using class_weight for imbalanced data.")
    elif stats.get("class_weight") is not None:
        print("Class weights disabled (--no_class_weight). Use for with/without balancing comparison.")

    if args.model == "small":
        model = build_cnn_small(input_shape=(*IMG_SIZE, 3), num_classes=num_classes)
    else:
        model = build_cnn(input_shape=(*IMG_SIZE, 3), num_classes=num_classes)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            os.path.join(args.output_dir, "best_model.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            mode="max",
        ),
    ]

    print("Training...")
    fit_kw = dict(
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=callbacks,
    )
    if class_weight is not None:
        fit_kw["class_weight"] = class_weight
    history = model.fit(train_gen, **fit_kw)

    # Save class names for inference
    with open(os.path.join(args.output_dir, "class_names.txt"), "w") as f:
        for c in class_names:
            f.write(c + "\n")

    # Training/validation curves
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train")
    plt.plot(history.history["val_accuracy"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Accuracy")
    plt.grid(True, alpha=0.3)
    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train")
    plt.plot(history.history["val_loss"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "training_curves.png"), dpi=150)
    plt.close()
    print("Saved training curves to", args.output_dir)
    print("Best model saved as best_model.keras")


if __name__ == "__main__":
    main()
