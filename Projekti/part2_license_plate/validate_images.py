"""Move images that PIL cannot open from data/train/ to data/corrupted/. Run before train_cnn.py."""
import io
import os
import shutil

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(SCRIPT_DIR, "data", "train")
CORRUPTED_DIR = os.path.join(SCRIPT_DIR, "data", "corrupted")  # outside train/ so Keras does not see as class
EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".heic")

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

try:
    from PIL import Image
except ImportError:
    print("PIL not available, skipping validate_images")
    exit(0)


def main():
    if not os.path.isdir(TRAIN_DIR):
        print("Train dir not found:", TRAIN_DIR)
        return
    moved = 0
    for root, _, files in os.walk(TRAIN_DIR, topdown=True):
        rel = os.path.relpath(root, TRAIN_DIR)
        if rel == ".":
            continue
        class_name = rel.split(os.sep)[0]
        if class_name.startswith(".") or class_name == "corrupted":
            continue
        for f in files:
            if f.startswith(".") or not f.lower().endswith(EXTENSIONS):
                continue
            path = os.path.join(root, f)
            if not os.path.isfile(path):
                continue
            try:
                img = Image.open(path)
                img.load()
                img.convert("RGB")
                with open(path, "rb") as fp:
                    buf = io.BytesIO(fp.read())
                img2 = Image.open(buf)
                img2.load()
                img2.convert("RGB")
            except Exception:
                dest_class = os.path.join(CORRUPTED_DIR, class_name)
                os.makedirs(dest_class, exist_ok=True)
                dest = os.path.join(dest_class, f)
                if os.path.isfile(dest):
                    os.remove(dest)
                shutil.move(path, dest)
                print("Moved (corrupted):", os.path.join(rel, f), "-> data/corrupted/")
                moved += 1
    if moved == 0:
        print("All images OK. No corrupted files found.")
    else:
        print("Moved", moved, "corrupted image(s) to", CORRUPTED_DIR)


if __name__ == "__main__":
    main()
