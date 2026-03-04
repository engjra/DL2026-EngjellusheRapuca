"""
Part 1: CNN on Iris dataset.
- Leave-One-Out Cross-Validation (optional) or fixed train/test split.
- Compare CNN hyperparameters: layers, filters, padding, stride, max-pooling, activation.
- Feature selection analysis and CNN interpretability (what the model learned).
All experiments use fixed seeds (Python, NumPy, TensorFlow) for reproducibility.
"""
import os
# Suppress TensorFlow INFO/WARNING (e.g. "AVX not available" on some CPUs); script still runs.
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import LeaveOneOut, train_test_split, StratifiedKFold
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn.feature_selection import mutual_info_classif
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, backend as K

from load_iris_data import load_iris, get_data_source, get_dataset_stats


# --- Reshape 4 features for CNN: treat as 2x2 single-channel "image" ---
def reshape_for_cnn(X):
    """X: (n, 4) -> (n, 2, 2, 1)."""
    n = X.shape[0]
    return X.reshape(n, 2, 2, 1).astype(np.float32)


def build_cnn(
    input_shape=(2, 2, 1),
    num_classes=3,
    conv_filters=(8, 16),
    kernel_size=(2, 2),
    padding="same",
    strides=(1, 1),
    use_maxpool=True,
    activation="relu",
    dense_units=16,
    dropout=0.2,
):
    """Build a small CNN for 2x2 Iris 'images'. MaxPool only after first conv to avoid negative dims (2x2 -> 1x1)."""
    model = keras.Sequential()
    model.add(layers.Input(shape=input_shape))
    for i, f in enumerate(conv_filters):
        model.add(layers.Conv2D(f, kernel_size, strides=strides, padding=padding, activation=activation, name=f"conv_{i}"))
        # Only add MaxPool after first conv: 2x2 -> 1x1. Second conv output is 1x1; pooling 2x2 would give negative size.
        if use_maxpool and i == 0:
            model.add(layers.MaxPooling2D(pool_size=(2, 2), name=f"pool_{i}"))
    model.add(layers.Flatten())
    model.add(layers.Dense(dense_units, activation=activation))
    model.add(layers.Dropout(dropout))
    model.add(layers.Dense(num_classes, activation="softmax"))
    return model


def train_and_evaluate(
    X_train, y_train, X_test, y_test,
    class_names,
    config_name="default",
    epochs=80,
    batch_size=8,
    verbose=0,
    seed=42,
    use_early_stopping=True,
    patience=10,
):
    """Train one CNN config and return accuracy, history, model, predictions, and stopped_epoch."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    model = build_cnn(
        conv_filters=config_name.get("conv_filters", (8, 16)),
        kernel_size=config_name.get("kernel_size", (2, 2)),
        padding=config_name.get("padding", "same"),
        strides=config_name.get("strides", (1, 1)),
        use_maxpool=config_name.get("use_maxpool", True),
        activation=config_name.get("activation", "relu"),
        dense_units=config_name.get("dense_units", 16),
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = []
    if use_early_stopping:
        callbacks.append(
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=patience,
                restore_best_weights=True,
                mode="max",
            )
        )
    hist = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        verbose=verbose,
        callbacks=callbacks,
    )
    stopped_epoch = len(hist.history["accuracy"])
    if callbacks and hasattr(callbacks[0], "stopped_epoch"):
        stopped_epoch = getattr(callbacks[0], "stopped_epoch", stopped_epoch)
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    acc = accuracy_score(y_test, y_pred)
    return acc, hist, model, y_pred, stopped_epoch


def run_loocv(X, y, class_names, config, epochs=50, batch_size=8, seed=42):
    """Leave-One-Out Cross-Validation for one config. Returns mean accuracy and all predictions."""
    loo = LeaveOneOut()
    preds, truths = [], []
    for train_idx, test_idx in loo.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        tf.keras.backend.clear_session()
        _, _, model, y_pred, _ = train_and_evaluate(
            X_train, y_train, X_test, y_test, class_names,
            config_name=config, epochs=epochs, batch_size=batch_size, seed=seed,
        )
        preds.append(y_pred[0])
        truths.append(y_test[0])
    return accuracy_score(truths, preds), np.array(truths), np.array(preds)


def run_kfold(X, y, class_names, config, n_splits=5, epochs=50, batch_size=8, seed=42):
    """
    M-fold stratified cross-validation (Section 3.1).
    Trains n_splits times, each time leaving one fold out for testing.
    Returns mean accuracy and lists of y_true, y_pred over all folds.
    """
    kfold = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    preds, truths = [], []
    for train_idx, test_idx in kfold.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        tf.keras.backend.clear_session()
        _, _, _, y_pred, _ = train_and_evaluate(
            X_train, y_train, X_test, y_test, class_names,
            config_name=config, epochs=epochs, batch_size=batch_size, seed=seed,
        )
        preds.extend(y_pred)
        truths.extend(y_test)
    return accuracy_score(truths, preds), np.array(truths), np.array(preds)


def run_hyperparameter_comparison(X, y, class_names, use_loocv=False, epochs=60, seed=42):
    """Compare multiple CNN configurations. Same train/test split for all if not LOOCV."""
    X_cnn = reshape_for_cnn(X)
    if use_loocv:
        # LOOCV for one config is slow; we do fixed split for comparison, then optional single LOOCV for best
        train_idx, test_idx = next(LeaveOneOut().split(X))  # just to get indices
        # Use a single 80/20 split for fair comparison across configs
        X_train, X_test, y_train, y_test = train_test_split(X_cnn, y, test_size=0.2, stratify=y, random_state=seed)
    else:
        X_train, X_test, y_train, y_test = train_test_split(X_cnn, y, test_size=0.2, stratify=y, random_state=seed)

    configs = [
        {"name": "Baseline (ReLU, maxpool)", "conv_filters": (8, 16), "kernel_size": (2, 2), "padding": "same", "strides": (1, 1), "use_maxpool": True, "activation": "relu", "dense_units": 16},
        {"name": "No max-pooling", "conv_filters": (8, 16), "kernel_size": (2, 2), "padding": "same", "strides": (1, 1), "use_maxpool": False, "activation": "relu", "dense_units": 16},
        {"name": "More filters", "conv_filters": (16, 32), "kernel_size": (2, 2), "padding": "same", "strides": (1, 1), "use_maxpool": True, "activation": "relu", "dense_units": 32},
        {"name": "tanh activation", "conv_filters": (8, 16), "kernel_size": (2, 2), "padding": "same", "strides": (1, 1), "use_maxpool": True, "activation": "tanh", "dense_units": 16},
        {"name": "3 conv layers", "conv_filters": (8, 16, 24), "kernel_size": (2, 2), "padding": "same", "strides": (1, 1), "use_maxpool": True, "activation": "relu", "dense_units": 16},
        {"name": "Larger dense", "conv_filters": (8, 16), "kernel_size": (2, 2), "padding": "same", "strides": (1, 1), "use_maxpool": True, "activation": "relu", "dense_units": 64},
    ]

    results = []
    best_acc, best_name, best_model, best_hist, best_y_pred, best_config = 0, None, None, None, None, None
    best_stopped_epoch = 0
    for c in configs:
        name = c["name"]
        cfg = {k: v for k, v in c.items() if k != "name"}
        tf.keras.backend.clear_session()
        acc, hist, model, y_pred, stopped_epoch = train_and_evaluate(
            X_train, y_train, X_test, y_test, class_names,
            config_name=cfg, epochs=epochs, batch_size=8, seed=seed, use_early_stopping=True, patience=10,
        )
        results.append((name, acc))
        if acc > best_acc:
            best_acc, best_name, best_model, best_hist, best_y_pred, best_config = acc, name, model, hist, y_pred, cfg
            best_stopped_epoch = stopped_epoch

    # Plot training/validation accuracy for best model
    out_dir = os.path.join(os.path.dirname(__file__), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    if best_hist:
        plt.figure(figsize=(8, 5))
        plt.plot(best_hist.history["accuracy"], label="Training accuracy")
        plt.plot(best_hist.history["val_accuracy"], label="Validation accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title(f"Best config: {best_name}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "part1_training_validation_accuracy.png"), dpi=150)
        plt.close()

    # Confusion matrix for best model
    cm = confusion_matrix(y_test, best_y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (best CNN)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "part1_confusion_matrix.png"), dpi=150)
    plt.close()

    # Bar chart: config vs accuracy
    names = [r[0] for r in results]
    accs = [r[1] for r in results]
    plt.figure(figsize=(10, 5))
    plt.barh(range(len(names)), accs, color="steelblue", alpha=0.8)
    plt.yticks(range(len(names)), names, fontsize=9)
    plt.xlabel("Accuracy")
    plt.title("CNN hyperparameter comparison (same train/test split)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "part1_hyperparameter_comparison.png"), dpi=150)
    plt.close()

    with open(os.path.join(out_dir, "part1_hyperparameter_table.txt"), "w") as f:
        f.write("CNN hyperparameter comparison (fixed 80/20 stratified split, seed=42)\n")
        f.write("Config\tAccuracy\n")
        for name, acc in results:
            f.write("%s\t%.6f\n" % (name, acc))
        f.write("\nBest config: %s (accuracy=%.6f, stopped_epoch=%d)\n" % (best_name, best_acc, best_stopped_epoch))

    return results, best_model, best_config, X_train, y_train, X_test, y_test, best_y_pred, class_names, out_dir, best_stopped_epoch


def feature_selection_analysis(X, y, feature_names, class_names, out_dir):
    """Mutual information for feature importance; save plot."""
    mi = mutual_info_classif(X, y, random_state=42)
    order = np.argsort(mi)[::-1]
    plt.figure(figsize=(8, 4))
    plt.bar([feature_names[i] for i in order], mi[order], color="teal", alpha=0.8)
    plt.xlabel("Feature")
    plt.ylabel("Mutual information with class")
    plt.title("Feature importance (mutual information)")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "part1_feature_selection_mi.png"), dpi=150)
    plt.close()
    return mi, order


def cnn_interpretability(model, X_sample, feature_names, class_names, out_dir):
    """
    Interpret what the CNN learned: gradient-based sensitivity for the 4 input features.
    We use a single sample and compute gradient of predicted class score w.r.t. input.
    """
    # Input to model is (2,2,1); we need to map back to 4 features: [0,0,0], [0,1,0], [1,0,0], [1,1,0]
    if len(X_sample.shape) == 3:
        X_sample = X_sample[np.newaxis, ...]
    inp = tf.Variable(X_sample, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(inp)
        logits = model(inp, training=False)
        pred_class = tf.argmax(logits[0])
        score = logits[0][pred_class]
    grads = tape.gradient(score, inp).numpy().squeeze()
    # grads may be (2,2) or (2,2,1) after squeeze; take the 4 spatial values in order
    if grads.ndim == 2:
        feat_grads = np.array([grads[0, 0], grads[0, 1], grads[1, 0], grads[1, 1]])
    else:
        feat_grads = np.array([grads[0, 0, 0], grads[0, 1, 0], grads[1, 0, 0], grads[1, 1, 0]])
    feat_grads = np.abs(feat_grads)
    order = np.argsort(feat_grads)[::-1]
    plt.figure(figsize=(8, 4))
    plt.bar([feature_names[i] for i in order], feat_grads[order], color="coral", alpha=0.8)
    plt.xlabel("Feature")
    plt.ylabel("|Gradient| (sensitivity)")
    plt.title("CNN interpretability: input sensitivity for one sample")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "part1_cnn_interpretability.png"), dpi=150)
    plt.close()
    return feat_grads


def main():
    random.seed(42)
    np.random.seed(42)
    tf.random.set_seed(42)

    print("Loading Iris dataset (assignment: use only Moodle/UCI dataset)...")
    X, y, feature_names, class_names = load_iris()
    data_source = get_data_source()
    n_total, samples_per_class = get_dataset_stats()
    if n_total is not None:
        print("Total samples:", n_total)
        print("Samples per class:", dict(zip(class_names, samples_per_class)))
    print("Data source:", data_source)
    print("Samples:", X.shape[0], "Features:", X.shape[1], "Classes:", list(class_names))
    assert X.shape[0] == 150, "Full IRIS dataset must have 150 samples; got %d" % X.shape[0]

    print("Running hyperparameter comparison (fixed 80/20 split, EarlyStopping)...")
    results, best_model, best_config, X_train, y_train, X_test, y_test, y_pred, class_names, out_dir, stopped_epoch = run_hyperparameter_comparison(
        X, y, class_names, use_loocv=False, epochs=80, seed=42,
    )
    print("\n--- Config vs Accuracy ---")
    for name, acc in results:
        print(f"  {name}: {acc:.4f}")
    best_name = [r[0] for r in results if r[1] == max(a for _, a in results)][0]
    print("\nBest config:", best_name, "| Stopped at epoch:", stopped_epoch)

    print("\nFeature selection (mutual information)...")
    mi, order = feature_selection_analysis(X, y, feature_names, class_names, out_dir)
    print("Feature order by MI:", [feature_names[i] for i in order])

    print("\nCNN interpretability (gradient sensitivity)...")
    X_cnn = reshape_for_cnn(X)
    cnn_interpretability(best_model, X_cnn[0], feature_names, class_names, out_dir)

    best_acc = max(a for _, a in results)
    mi_order_str = ", ".join([feature_names[i] for i in order])
    with open(os.path.join(out_dir, "part1_answers.txt"), "w") as f:
        f.write("Section 4 – Practical Application: answers to the assignment questions\n")
        f.write("=" * 60 + "\n\n")
        f.write("Dataset: " + data_source + " | Total samples: 150 | No samples removed.\n\n")
        f.write("1. Does changing the hyper-parameters of the CNN improve classification performance?\n")
        f.write("   Evidence: part1_hyperparameter_comparison.png and part1_hyperparameter_table.txt.\n")
        f.write("   Best config: %s with accuracy %.4f. Training stopped at epoch %d (EarlyStopping, patience=10).\n\n" % (best_name, best_acc, stopped_epoch))
        f.write("2. How do you select the best features for training the model?\n")
        f.write("   Method: mutual information (part1_feature_selection_mi.png). Order (highest first): %s.\n\n" % mi_order_str)
        f.write("3. Can you identify the features that the CNN has learned from the data?\n")
        f.write("   Method: gradient-based sensitivity (part1_cnn_interpretability.png). Compare with MI ranking for agreement/disagreement.\n\n")
        f.write("Justification: Why CNN on tabular data?\n")
        f.write("- The assignment requires applying a CNN. Iris has 4 features; we reshape to 2x2x1 to obtain a minimal 'spatial' input.\n")
        f.write("- Reshaping implies an arbitrary spatial prior (e.g. [sepal_l, sepal_w; petal_l, petal_w]); there is no true 2D structure in Iris.\n")
        f.write("- Limitations: convolutions on 2x2 offer limited receptive field; the model is effectively a small MLP with a structural prior. Results are still comparable to standard classifiers.\n")
    print("Saved part1_answers.txt")

    # Optional: run LOOCV for best config (slow)
    # acc_loocv, yt, yp = run_loocv(X_cnn, y, class_names, best_config, epochs=40)
    # print("LOOCV accuracy (best config):", acc_loocv)

    print("\nOutputs saved to:", out_dir)
    print("\n--- Requirement 3.1 (LOOCV / M-fold) ---")
    print("For unbiased evaluation as per the assignment, also run:")
    print("  python run_loocv.py   → Leave-One-Out (150 training runs)")
    print("  python run_kfold.py   → 5-fold cross-validation (faster)")
    print("Results are saved in outputs/ for the report.")
    print("Done.")


if __name__ == "__main__":
    main()
