"""Accuracy, precision, recall, F1 and confusion matrix (validation split)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from gesture_classifier import load_model
from utils import ROOT


def evaluate(task, split):
    path = ROOT / "dataset" / split / f"{task}.npz"
    if not path.exists():
        sys.exit(f"Missing {path}. Run extract_landmarks.py first.")
    data = np.load(path)
    model, labels = load_model(task)
    if labels != data["labels"].tolist():
        sys.exit("Model and data have different classes. Train again.")
    with torch.no_grad():
        predicted = model(torch.from_numpy(data["x"])).argmax(1).numpy()
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    np.add.at(matrix, (data["y"], predicted), 1)
    correct = np.diag(matrix)
    precision = correct / np.maximum(matrix.sum(0), 1)
    recall = correct / np.maximum(matrix.sum(1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    lines = ["class,precision,recall,f1,samples"]
    lines += [f"{n},{p:.3f},{r:.3f},{f:.3f},{s}" for n, p, r, f, s in
              zip(labels, precision, recall, f1, matrix.sum(1))]
    lines.append(f"accuracy,{correct.sum() / matrix.sum():.4f}")
    lines.append(f"macro_average,{precision.mean():.3f},{recall.mean():.3f},{f1.mean():.3f}")
    folder = ROOT / "outputs" / "results"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{task}_{split}.csv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    plt.figure(figsize=(9, 8))
    plt.imshow(matrix, cmap="Blues")
    plt.colorbar()
    plt.xticks(range(len(labels)), labels, rotation=90)
    plt.yticks(range(len(labels)), labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"{task} confusion matrix ({split})")
    plt.tight_layout()
    plt.savefig(folder / f"{task}_{split}_confusion.png", dpi=120)
    plt.close()


def main(split="validation"):
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["letters", "words"], required=True)
    evaluate(parser.parse_args().task, split)


if __name__ == "__main__":
    main()
