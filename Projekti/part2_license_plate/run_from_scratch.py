#!/usr/bin/env python3
"""
Part 2 – Run from scratch: prepare data, validate images, train, evaluate.
Run from part2_license_plate:  python run_from_scratch.py
Optional:  python run_from_scratch.py --epochs 20
"""
import os
import sys
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)


def run(args, desc):
    print("\n" + "=" * 60)
    print(" ", desc)
    print("=" * 60)
    r = subprocess.run([sys.executable] + args, cwd=SCRIPT_DIR)
    if r.returncode != 0:
        print("ERROR: %s failed (exit %d)." % (desc, r.returncode))
        sys.exit(r.returncode)
    print(" OK.")


def main():
    try:
        import tensorflow as tf
    except ImportError:
        print("ERROR: TensorFlow not found. Install for this Python:")
        print("  ", sys.executable, "-m pip install tensorflow")
        print("Then run again: python run_from_scratch.py")
        sys.exit(1)

    epochs = "30"
    argv = sys.argv[1:]
    for i, arg in enumerate(argv):
        if arg == "--epochs" and i + 1 < len(argv):
            epochs = argv[i + 1]
            break

    print("Part 2 – from scratch (data_dir=data, epochs=%s)" % epochs)
    print("Python:", sys.executable)

    run(["prepare_data.py"], "1. prepare_data.py")
    run(["validate_images.py"], "2. validate_images.py")

    print("\n" + "=" * 60)
    print("  3. train_cnn.py")
    print("=" * 60)
    r = subprocess.run([sys.executable, "train_cnn.py", "--data_dir", "data", "--epochs", epochs], cwd=SCRIPT_DIR)
    if r.returncode != 0:
        print("\nTraining failed (e.g. TensorFlow may crash on some macOS).")
        run(["show_figure1.py"], "5. show_figure1.py")
        print("\n  For full results run training and evaluation in Google Colab (run_part2_in_colab.ipynb).")
        sys.exit(0)

    run(["evaluate.py", "--model_path", "outputs/best_model.keras", "--data_dir", "data"], "4. evaluate.py")
    run(["show_figure1.py"], "5. show_figure1.py")

    print("\n" + "=" * 60)
    print("  DONE. outputs/best_model.keras, confusion_matrix.png, training_curves.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
