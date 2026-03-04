#!/usr/bin/env python3
"""
Part 2: Run a second training (without class_weight) and save to outputs_no_weight/.
Does not modify outputs/ (current results with class_weight stay as they are).

Usage (from part2_license_plate/):
  python run_second_training.py

Then run the comparison script to generate the comparison document:
  python compare_two_runs.py
"""
import os
import sys
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

OUTPUTS_DEFAULT = "outputs"
OUTPUTS_NO_WEIGHT = "outputs_no_weight"


def run_cmd(args, desc):
    print("\n" + "=" * 60)
    print(" ", desc)
    print("=" * 60)
    r = subprocess.run([sys.executable] + args, cwd=SCRIPT_DIR)
    if r.returncode != 0:
        print("ERROR: %s failed (exit %d)." % (desc, r.returncode))
        sys.exit(r.returncode)
    print(" OK.")


def main():
    print("Part 2 – Second training run (no class_weight)")
    print("Existing results in '%s/' are left unchanged." % OUTPUTS_DEFAULT)
    print("New results will be saved to '%s/'." % OUTPUTS_NO_WEIGHT)

    run_cmd(
        [
            "train_cnn.py",
            "--data_dir", "data",
            "--no_class_weight",
            "--output_dir", OUTPUTS_NO_WEIGHT,
        ],
        "1. train_cnn.py (no class_weight) -> %s/" % OUTPUTS_NO_WEIGHT,
    )

    run_cmd(
        [
            "evaluate.py",
            "--model_path", os.path.join(OUTPUTS_NO_WEIGHT, "best_model.keras"),
            "--data_dir", "data",
            "--output_dir", OUTPUTS_NO_WEIGHT,
        ],
        "2. evaluate.py on model from %s/" % OUTPUTS_NO_WEIGHT,
    )

    print("\n" + "=" * 60)
    print("  Done. Two versions now:")
    print("    - %s/  (training WITH class_weight)" % OUTPUTS_DEFAULT)
    print("    - %s/  (training WITHOUT class_weight)" % OUTPUTS_NO_WEIGHT)
    print("  Run:  python compare_two_runs.py  to generate comparison document.")
    print("=" * 60)


if __name__ == "__main__":
    main()
