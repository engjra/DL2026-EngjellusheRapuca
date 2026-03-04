"""
Part 2: Run trained model on real-world images (dataset_kosovo_plates).
Use --images_dir to point to the folder with images; default is ../dataset_kosovo_plates.
"""
import os
import argparse
import numpy as np
from tensorflow import keras
from data_loader import load_images_from_folder, IMG_SIZE


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, default="outputs/best_model.keras")
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    _default_images = os.path.join(os.path.dirname(_script_dir), "dataset_kosovo_plates")
    p.add_argument("--images_dir", type=str, default=_default_images,
                   help="Folder with images to predict (default: dataset_kosovo_plates)")
    p.add_argument("--class_names_file", type=str, default="outputs/class_names.txt")
    p.add_argument("--output", type=str, default="", help="Save predictions to this file (e.g. outputs/real_world_predictions.txt)")
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.isfile(args.model_path):
        print("Model not found:", args.model_path)
        return
    if not os.path.isdir(args.images_dir):
        print("Images dir not found:", args.images_dir)
        print("Create it and add captured images (e.g. license plates / traffic signs).")
        return

    model = keras.models.load_model(args.model_path)
    if os.path.isfile(args.class_names_file):
        with open(args.class_names_file) as f:
            class_names = [line.strip() for line in f if line.strip()]
    else:
        class_names = [str(i) for i in range(model.output_shape[-1])]

    X, paths = load_images_from_folder(args.images_dir, target_size=IMG_SIZE)
    if len(X) == 0:
        print("No images found in", args.images_dir)
        if args.output:
            os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
            with open(args.output, "w") as f:
                f.write("Real-world predictions (predict_real_world.py)\n---\nNo images found in %s.\n---\n" % args.images_dir)
        return

    probs = model.predict(X, verbose=0)
    preds = np.argmax(probs, axis=1)
    lines = []
    print("\n--- Real-world predictions ---")
    for path, pred, prob in zip(paths, preds, probs):
        name = class_names[pred] if pred < len(class_names) else str(pred)
        conf = prob[pred]
        line = f"  {os.path.basename(path)} -> {name} (confidence: {conf:.3f})"
        print(line)
        lines.append(line)
    print("---")
    if args.output:
        d = os.path.dirname(args.output)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(args.output, "w") as f:
            f.write("Real-world predictions (predict_real_world.py)\n")
            f.write("Deployment set must be disjoint from training data. Do not use images from data/train/.\n")
            f.write("---\n")
            f.write("Image\tPredicted_class\tConfidence\n")
            for path, pred, prob in zip(paths, preds, probs):
                name = class_names[pred] if pred < len(class_names) else str(pred)
                conf = prob[pred]
                f.write("%s\t%s\t%.4f\n" % (os.path.basename(path), name, conf))
            f.write("---\n")
            f.write("\n".join(lines) + "\n")
        print("Saved to", args.output)
    return preds, probs, paths, class_names


if __name__ == "__main__":
    main()
