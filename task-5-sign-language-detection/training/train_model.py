"""Train our letter network and/or word LSTM.

python training/train_model.py --task letters --epochs 1
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from gesture_classifier import NETWORKS, save_model
from utils import ROOT, load_config


def load_split(split, task):
    path = ROOT / "dataset" / split / f"{task}.npz"
    if not path.exists():
        sys.exit(f"Missing {path}\nRun: python training/extract_landmarks.py --task {task}")
    data = np.load(path)
    return torch.from_numpy(data["x"]), torch.from_numpy(data["y"]).long(), data["labels"].tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["letters", "words"], required=True)
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    task = args.task
    epochs = args.epochs or load_config()["training"][f"{task[:-1]}_epochs"]
    torch.manual_seed(42)
    x, y, labels = load_split("train", task)
    val_x, val_y, _ = load_split("validation", task)
    loader = DataLoader(TensorDataset(x, y), shuffle=True,
                        batch_size=64 if task == "letters" else 8)
    model = NETWORKS[task](len(labels))
    optimiser = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_function = nn.CrossEntropyLoss()
    best = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch, target in loader:
            noisy = batch + torch.randn_like(batch) * 0.01 * (batch != 0)
            optimiser.zero_grad()
            loss = loss_function(model(noisy), target)
            loss.backward()
            optimiser.step()
            total += loss.item() * len(target)
        model.eval()
        with torch.no_grad():
            accuracy = (model(val_x).argmax(1) == val_y).float().mean().item()
        print(f"epoch {epoch}/{epochs}  loss {total / len(y):.3f}  "
              f"validation accuracy {accuracy:.3f}", flush=True)
        if accuracy > best:
            best = accuracy
            save_model(task, model, labels)
    print(f"Saved models/saved_weights/{task}.pt")


if __name__ == "__main__":
    main()
