"""Copy CarPlates.png to outputs/ as Figure 1 for the report."""
import os
import shutil

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJEKTI = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
# Look in part2_license_plate first, then in Projekti/ (README: Figure 1 in Projekti/CarPlates.png)
FIGURE1_CANDIDATES = [
    os.path.join(SCRIPT_DIR, "CarPlates.png"),
    os.path.join(PROJEKTI, "CarPlates.png"),
]
OUTPUTS = os.path.join(SCRIPT_DIR, "outputs")
OUTPUT_FIGURE = os.path.join(OUTPUTS, "Figure1_CarPlates.png")


def main():
    os.makedirs(OUTPUTS, exist_ok=True)
    figure1_path = None
    for p in FIGURE1_CANDIDATES:
        if os.path.isfile(p):
            figure1_path = p
            break
    if not figure1_path:
        print("CarPlates.png not found. Tried:", FIGURE1_CANDIDATES)
        print("Place CarPlates.png in part2_license_plate/ or in Projekti/. Skipping copy (pipeline continues).")
        return
    shutil.copy2(figure1_path, OUTPUT_FIGURE)
    print("Figure 1 copied to:", OUTPUT_FIGURE)
    print('Use this file in your PDF report as: "Figure 1: Car Plates (c)."')


if __name__ == "__main__":
    main()
