import argparse
import json

import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from src.utils import DEVICE, EYE_TRANSFORM, ROOT, load_config, load_trained


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="test")
    split = parser.parse_args().split
    config = load_config()
    model = load_trained(config["drowsiness_weights"], 2)
    data = datasets.ImageFolder(ROOT / "dataset/drowsiness" / split, EYE_TRANSFORM)
    matrix = [[0, 0], [0, 0]]
    with torch.inference_mode():
        for images, labels in DataLoader(data, 128):
            closed = model(images.to(DEVICE)).softmax(1)[:, 1].cpu()
            for truth, p in zip(labels.tolist(), closed.tolist()):
                matrix[truth][int(p >= config["sleep_threshold"])] += 1
    (tn, fp), (fn, tp) = matrix
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    report = {"split": split, "accuracy": (tp + tn) / len(data),
              "precision_sleeping": precision, "recall_sleeping": recall,
              "f1_sleeping": 2 * precision * recall / max(precision + recall, 1e-9),
              "confusion_matrix_rows_true_awake_sleeping": matrix}
    print(json.dumps(report, indent=2))
    (ROOT / f"outputs/results/drowsiness_{split}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
