#!/usr/bin/env python3
"""
Part 2: Compare the two training runs (with vs without class_weight) and write
a comparison document for the report.

Reads:
  - outputs/classification_report.txt          (training with class_weight)
  - outputs_no_weight/classification_report.txt (training without class_weight)

Writes:
  - outputs/comparison_with_vs_without_balance.md

Run from part2_license_plate/:  python compare_two_runs.py
"""
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUTS = os.path.join(SCRIPT_DIR, "outputs")
OUTPUTS_NO_WEIGHT = os.path.join(SCRIPT_DIR, "outputs_no_weight")
COMPARISON_FILE = os.path.join(OUTPUTS, "comparison_with_vs_without_balance.md")


def read_report(path):
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def main():
    path_with = os.path.join(OUTPUTS, "classification_report.txt")
    path_without = os.path.join(OUTPUTS_NO_WEIGHT, "classification_report.txt")

    report_with = read_report(path_with)
    report_without = read_report(path_without)

    lines = [
        "# Comparison: training with vs without class_weight",
        "",
        "Two training runs were performed on the same data and same architecture:",
        "",
        "1. **With class_weight** (inverse frequency when imbalance > 2:1) → results in `outputs/`",
        "2. **Without class_weight** (`--no_class_weight`) → results in `outputs_no_weight/`",
        "",
        "Validation set is the same for both (same split, same seed).",
        "",
        "---",
        "",
        "## 1. With class_weight (`outputs/`)",
        "",
        "```",
        report_with.strip() if report_with else "(file not found: outputs/classification_report.txt)",
        "```",
        "",
        "---",
        "",
        "## 2. Without class_weight (`outputs_no_weight/`)",
        "",
        "```",
        report_without.strip() if report_without else "(file not found: outputs_no_weight/classification_report.txt — run run_second_training.py first)",
        "```",
        "",
        "---",
        "",
        "## 3. Summary for the report",
        "",
        "In the report, compare accuracy, precision, recall, and F1 per class for the two runs. "
        "Discuss which configuration gives a better trade-off (e.g. minority-class recall vs majority-class recall) "
        "and why (e.g. class_weight can overcorrect and push the model to predict mostly the minority class).",
        "",
    ]

    os.makedirs(OUTPUTS, exist_ok=True)
    with open(COMPARISON_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("Written:", COMPARISON_FILE)
    if not report_without:
        print("Note: Run 'python run_second_training.py' first to generate outputs_no_weight/.")


if __name__ == "__main__":
    main()
