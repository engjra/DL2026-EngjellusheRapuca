"""
Part 2: Load images from data_dir/train/ with one subdir per class (supports nested dirs). Augmentation for training. HEIC if pillow-heif installed.
"""
import os
import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing import image as keras_image
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = (64, 64)  # adjust if your images are different
BATCH_SIZE = 32

# HEIC support (iPhone photos): register with PIL so Image.open() works
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC_SUPPORTED = True
except ImportError:
    HEIC_SUPPORTED = False

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".heic")


def get_class_names(data_dir, split="train"):
    """Infer class names from subfolder names under data_dir/split/."""
    path = os.path.join(data_dir, split)
    if not os.path.isdir(path):
        return []
    return sorted([d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)) and not d.startswith(".") and d != "corrupted"])


def _collect_and_validate_paths(train_dir, class_names, target_size, seed, validation_split=0.2):
    """Collect (path, class_idx) and validate each by loading from path; return train/val lists."""
    np.random.seed(seed)
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    all_paths, all_labels = [], []
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".heic")
    for class_name in class_names:
        d = os.path.join(train_dir, class_name)
        if not os.path.isdir(d):
            continue
        # Recursive: images may be in class_name/ or in a subfolder
        for root, _, files in os.walk(d):
            for f in files:
                if f.startswith(".") or not f.lower().endswith(exts):
                    continue
                path = os.path.join(root, f)
                try:
                    arr = _load_single_image(path, target_size)
                    if arr is not None and arr.size > 0:
                        all_paths.append(path)
                        all_labels.append(class_to_idx[class_name])
                except Exception:
                    pass  # skip corrupted
    all_paths = np.array(all_paths)
    all_labels = np.array(all_labels)
    n = len(all_paths)
    idx = np.random.permutation(n)
    split_at = int(n * (1 - validation_split))
    train_idx, val_idx = idx[:split_at], idx[split_at:]
    return (all_paths[train_idx], all_labels[train_idx]), (all_paths[val_idx], all_labels[val_idx])


def _load_all_arrays(paths, target_size):
    """Load all images from paths into one numpy array (no I/O during training)."""
    out = []
    for i, path in enumerate(paths):
        try:
            arr = _load_single_image(path, target_size)
            out.append(arr)
        except Exception:
            out.append(np.zeros((*target_size, 3), dtype=np.float32) / 255.0)
    return np.array(out, dtype=np.float32)


class PreloadedSequence(keras.utils.Sequence):
    """Serves batches from preloaded numpy arrays only. No file I/O or PIL during fit() -> no BytesIO."""

    def __init__(self, X, y_labels, batch_size, class_indices, augment=False, seed=42):
        super().__init__()
        self.X = X
        self.y_labels = np.array(y_labels, dtype=np.int32)
        self.batch_size = batch_size
        self.class_indices = class_indices
        self.num_classes = len(class_indices)
        self.augment = augment
        self.seed = seed
        if augment:
            self.datagen = ImageDataGenerator(
                rescale=1.0 / 255,
                rotation_range=20,
                width_shift_range=0.2,
                height_shift_range=0.2,
                shear_range=0.2,
                zoom_range=0.2,
                horizontal_flip=True,
                brightness_range=[0.8, 1.2],
                fill_mode="nearest",
            )

    @property
    def classes(self):
        return self.y_labels

    def reset(self):
        pass

    def __len__(self):
        return int(np.ceil(len(self.X) / self.batch_size))

    def __getitem__(self, index):
        start = index * self.batch_size
        end = min(start + self.batch_size, len(self.X))
        X_batch = self.X[start:end]
        y_batch = self.y_labels[start:end]
        if self.augment:
            X_out = []
            for arr in X_batch:
                arr_255 = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
                aug = self.datagen.random_transform(arr_255)
                X_out.append(np.asarray(aug, dtype=np.float32) / 255.0)
            X_batch = np.array(X_out, dtype=np.float32)
        y_cat = keras.utils.to_categorical(y_batch, num_classes=self.num_classes)
        return X_batch, y_cat


def create_generators(
    data_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    seed=42,
):
    """
    Create train and validation generators using path-based loading (avoids BytesIO UnidentifiedImageError).
    Expects data_dir/train/ with subdirs per class.
    """
    train_dir = os.path.join(data_dir, "train")
    if not os.path.isdir(train_dir):
        train_dir = data_dir
    if train_dir == data_dir:
        class_names = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d)) and not d.startswith(".") and d != "corrupted"])
    else:
        class_names = get_class_names(data_dir, "train")
    class_indices = {c: i for i, c in enumerate(class_names)}

    (train_paths, train_labels), (val_paths, val_labels) = _collect_and_validate_paths(
        train_dir, class_names, target_size, seed, validation_split
    )
    n_train, n_val = len(train_paths), len(val_paths)
    n_total = n_train + n_val
    train_counts = np.bincount(train_labels, minlength=len(class_names))
    val_counts = np.bincount(val_labels, minlength=len(class_names))
    print("Dataset statistics (exact):")
    print("  Total images:", n_total)
    print("  Train:", n_train, "| Validation:", n_val)
    for i, c in enumerate(class_names):
        print("  %s: train=%d, val=%d" % (c, train_counts[i], val_counts[i]))
    if len(class_names) == 2:
        ratio = max(train_counts) / max(1, min(train_counts))
        print("  Imbalance ratio (train): %.2f" % ratio)
    print("Found %d images for training, %d for validation." % (n_train, n_val))
    if n_train == 0:
        raise ValueError("No valid training images found. Check data/train/ and run validate_images.py.")

    print("Loading all images into memory (avoids BytesIO during training)...")
    X_train = _load_all_arrays(train_paths, target_size)
    X_val = _load_all_arrays(val_paths, target_size)
    print("Done. Creating generators.")

    train_gen = PreloadedSequence(
        X_train, train_labels, batch_size, class_indices, augment=True, seed=seed
    )
    val_gen = PreloadedSequence(
        X_val, val_labels, batch_size, class_indices, augment=False, seed=seed
    )
    # Class weights for imbalanced data (imbalance > 2:1): inverse frequency
    class_weight = None
    if len(class_names) == 2:
        ratio = max(train_counts) / max(1, min(train_counts))
        if ratio > 2.0:
            total = float(train_counts.sum())
            class_weight = {i: total / (len(class_names) * train_counts[i]) for i in range(len(class_names))}
            print("Class weights applied (imbalance > 2:1):", class_weight)
    stats = {
        "n_total": n_total, "n_train": n_train, "n_val": n_val,
        "train_counts": train_counts, "val_counts": val_counts,
        "class_names": class_names, "class_weight": class_weight,
    }
    return train_gen, val_gen, class_indices, stats


def _load_single_image(path, target_size=IMG_SIZE):
    """Load one image by path string only (PIL opens file itself; no BytesIO)."""
    from PIL import Image
    pil_img = Image.open(path).copy()
    pil_img = pil_img.convert("RGB")
    pil_img = pil_img.resize((target_size[1], target_size[0]), Image.LANCZOS)
    return np.array(pil_img, dtype=np.float32) / 255.0


def load_images_from_folder(folder, target_size=IMG_SIZE):
    """Load all images from a folder (for real-world inference). Includes HEIC when pillow-heif is installed."""
    paths = []
    for f in os.listdir(folder):
        if f.lower().endswith(IMAGE_EXTENSIONS) and not f.startswith("."):
            paths.append(os.path.join(folder, f))
    paths.sort()
    X = []
    loaded_paths = []
    for p in paths:
        try:
            arr = _load_single_image(p, target_size=target_size)
            X.append(arr)
            loaded_paths.append(p)
        except Exception as e:
            print(f"Warning: could not load {os.path.basename(p)}: {e}")
    return np.array(X), loaded_paths
