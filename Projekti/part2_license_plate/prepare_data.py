"""
Prepare Part 2 training data from dataset_kaggle_car_plate and dataset_kosovo_plates.
Builds data/train/car_plate/ and data/train/kosovo_plate/ for train_cnn.py --data_dir data.
Deduplicates by content hash (same image copied only once). Renames Colab duplicate uploads.
HEIC converted to PNG if pillow-heif installed.
"""
import hashlib
import os
import shutil

try:
    from pillow_heif import register_heif_opener
    from PIL import Image
    register_heif_opener()
    HEIC_AVAILABLE = True
except ImportError:
    HEIC_AVAILABLE = False

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _find_projekti_root():
    """Find folder containing dataset_kaggle_car_plate or dataset_kosovo_plates."""
    for candidate in [SCRIPT_DIR, os.path.dirname(SCRIPT_DIR), os.path.dirname(os.path.dirname(SCRIPT_DIR))]:
        candidate = os.path.normpath(candidate)
        has_car = os.path.isdir(os.path.join(candidate, "dataset_kaggle_car_plate", "images")) or os.path.isdir(os.path.join(candidate, "archive", "images"))
        has_kosovo = any(os.path.isdir(os.path.join(candidate, d)) for d in ("dataset_kosovo_plates", "KosovoPlates", "KosoPlates"))
        if has_car or has_kosovo:
            return candidate
    return os.path.normpath(os.path.join(SCRIPT_DIR, ".."))


PROJEKTI = _find_projekti_root()

# Dataset folders under PROJEKTI (found automatically or default: parent of part2_license_plate)
ARCHIVE_DIR = os.path.join(PROJEKTI, "dataset_kaggle_car_plate")
ARCHIVE_IMAGES = os.path.join(ARCHIVE_DIR, "images")  # Larxel dataset has images/ subfolder
ARCHIVE_IMAGES_FALLBACK = os.path.join(PROJEKTI, "archive", "images")
KOSOVO_DIRS = [
    os.path.join(PROJEKTI, "dataset_kosovo_plates"),
    os.path.join(PROJEKTI, "KosovoPlates"),
    os.path.join(PROJEKTI, "KosoPlates"),
]

OUT_DIR = os.path.join(SCRIPT_DIR, "data", "train")
CLASS_CAR_PLATE = "car_plate"
CLASS_KOSOVO_PLATE = "kosovo_plate"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".heic")


def collect_images(folder, recursive=True):
    """Collect image paths from a folder (optionally recursive)."""
    paths = []
    if not os.path.isdir(folder):
        return paths
    if recursive:
        for root, _, files in os.walk(folder):
            for f in files:
                if f.lower().endswith(IMAGE_EXTENSIONS) and not f.startswith("."):
                    paths.append(os.path.join(root, f))
    else:
        for f in os.listdir(folder):
            if f.lower().endswith(IMAGE_EXTENSIONS) and not f.startswith("."):
                paths.append(os.path.join(folder, f))
    return paths


def copy_or_convert_image(src, dst):
    """Copy image to dst. If src is HEIC, convert to PNG (requires pillow-heif)."""
    ext = os.path.splitext(src)[1].lower()
    if ext == ".heic" and HEIC_AVAILABLE:
        img = Image.open(src).convert("RGB")
        dst_png = os.path.splitext(dst)[0] + ".png"
        img.save(dst_png, "PNG")
        return
    shutil.copy2(src, dst)


def _flatten_train_class_dirs():
    """Flatten nested dirs under data/train (e.g. kosovo_plate/dataset_kosovo_plates/ -> kosovo_plate/)."""
    if not os.path.isdir(OUT_DIR):
        return
    for class_name in os.listdir(OUT_DIR):
        class_dir = os.path.join(OUT_DIR, class_name)
        if not os.path.isdir(class_dir) or class_name.startswith(".") or class_name == "corrupted":
            continue
        while True:
            sub = [x for x in os.listdir(class_dir) if os.path.isdir(os.path.join(class_dir, x)) and not x.startswith(".")]
            if len(sub) != 1:
                break
            subdir = os.path.join(class_dir, sub[0])
            for f in os.listdir(subdir):
                src = os.path.join(subdir, f)
                dst = os.path.join(class_dir, f)
                if os.path.isfile(src):
                    shutil.move(src, dst)
            os.rmdir(subdir)
            print(f"Flattened {class_name}/{sub[0]} -> {class_name}/")


def _normalize_uploaded_filenames():
    """Rename 'file (2).py' to 'file.py' in script dir."""
    import re
    for f in os.listdir(SCRIPT_DIR):
        if f.startswith(".") or not os.path.isfile(os.path.join(SCRIPT_DIR, f)):
            continue
        base, ext = os.path.splitext(f)
        if not ext.lower() == ".py":
            if ext.lower() == ".png" and " (" in base and base.rstrip().endswith(")"):
                base_clean = base.split(" (")[0].strip()
                if base_clean:
                    src = os.path.join(SCRIPT_DIR, f)
                    dst = os.path.join(SCRIPT_DIR, base_clean + ext)
                    if src != dst:
                        shutil.move(src, dst)
                        print("Renamed", f, "->", base_clean + ext)
            continue
        if " (" in base and re.search(r"\s*\(\d+\)\s*$", base):
            base_clean = re.sub(r"\s*\(\d+\)\s*$", "", base).strip()
            if base_clean:
                src = os.path.join(SCRIPT_DIR, f)
                dst = os.path.join(SCRIPT_DIR, base_clean + ext)
                if src != dst:
                    shutil.move(src, dst)
                    print("Renamed", f, "->", base_clean + ext)


def main():
    _normalize_uploaded_filenames()
    os.makedirs(OUT_DIR, exist_ok=True)
    _flatten_train_class_dirs()
    print("Looking for datasets under PROJEKTI =", os.path.abspath(PROJEKTI))
    class_car = os.path.join(OUT_DIR, CLASS_CAR_PLATE)
    class_kosovo = os.path.join(OUT_DIR, CLASS_KOSOVO_PLATE)
    os.makedirs(class_car, exist_ok=True)
    os.makedirs(class_kosovo, exist_ok=True)

    # 1) Car License Plate Detection (Larxel) – from dataset_kaggle_car_plate/images (or archive/images)
    images_dir = ARCHIVE_IMAGES if os.path.isdir(ARCHIVE_IMAGES) else ARCHIVE_IMAGES_FALLBACK
    if os.path.isdir(images_dir):
        images = collect_images(images_dir, recursive=False)
        for i, src in enumerate(images):
            ext = os.path.splitext(src)[1].lower()
            out_ext = ".png" if (ext == ".heic" and HEIC_AVAILABLE) else ext
            dst = os.path.join(class_car, f"larxel_{i:05d}{out_ext}")
            if not os.path.isfile(dst) or os.path.getmtime(src) > os.path.getmtime(dst):
                copy_or_convert_image(src, dst)
        print(f"Car plate (Larxel, from internet): {len(images)} images -> {class_car}")
    else:
        print(f"Warning: dataset folder not found (tried {ARCHIVE_IMAGES!r}, {ARCHIVE_IMAGES_FALLBACK!r}).")
        print("         If you filled data/train via zip upload in Colab, ignore this.")

    # 2) Kosovo plates – from KosovoPlates or KosoPlates
    kosovo_dir = None
    for d in KOSOVO_DIRS:
        if os.path.isdir(d):
            kosovo_dir = d
            break
    if kosovo_dir:
        images = collect_images(kosovo_dir, recursive=False)
        for i, src in enumerate(images):
            ext = os.path.splitext(src)[1].lower()
            out_ext = ".png" if (ext == ".heic" and HEIC_AVAILABLE) else ext
            dst = os.path.join(class_kosovo, f"kosovo_{i:05d}{out_ext}")
            if not os.path.isfile(dst) or os.path.getmtime(src) > os.path.getmtime(dst):
                copy_or_convert_image(src, dst)
        print(f"Kosovo plates (annotated): {len(images)} images -> {class_kosovo}")
    else:
        print(f"Warning: No Kosovo folder found (tried under PROJEKTI: {[os.path.basename(d) for d in KOSOVO_DIRS]}).")
        print("         If you filled data/train/kosovo_plate via zip upload, ignore this.")

    if not HEIC_AVAILABLE:
        print("Note: Install pillow-heif (pip install pillow-heif) to include .heic (iPhone) photos in the dataset.")

    print(f"\nData prepared under {OUT_DIR}")
    print("(Looked for sources under PROJEKTI =", PROJEKTI + ")")
    print("Run:  python train_cnn.py --data_dir data --epochs 30")


if __name__ == "__main__":
    main()
