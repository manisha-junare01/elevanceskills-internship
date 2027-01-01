"""Age regression on UTKFace. File names start with the age: 25_0_1_date.jpg"""
import argparse
import random

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.utils import AGE_TRANSFORM, DEVICE, ROOT, build_model


class Faces(Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        age = int(self.files[i].name.split("_")[0])
        image = Image.open(self.files[i]).convert("RGB")
        return AGE_TRANSFORM(image), torch.tensor([age / 100], dtype=torch.float32)


def error(model, files):
    model.eval()
    total = 0.0
    with torch.inference_mode():
        for images, ages in DataLoader(Faces(files), 64):
            total += (model(images.to(DEVICE)).cpu() - ages).abs().sum().item()
    return 100 * total / len(files)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    epochs = parser.parse_args().epochs
    files = sorted(f for f in (ROOT / "dataset/age_estimation").rglob("*.jpg")
                   if f.name.split("_")[0].isdigit())
    if len(files) < 100:
        raise SystemExit("Put UTKFace images in dataset/age_estimation.")
    random.Random(42).shuffle(files)
    n = int(len(files) * 0.15)
    test, val, train = files[:n], files[n:2 * n], files[2 * n:]
    print("train/val/test:", len(train), len(val), len(test))
    model = build_model(1, pretrained=True).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    path = ROOT / "models/saved_weights/age.pt"
    best = float("inf")
    for epoch in range(epochs):
        model.train()
        for images, ages in DataLoader(Faces(train), 64, shuffle=True, drop_last=True):
            optimizer.zero_grad()
            nn.functional.smooth_l1_loss(model(images.to(DEVICE)), ages.to(DEVICE),
                                         beta=0.05).backward()
            optimizer.step()
        mae = error(model, val)
        print(f"epoch {epoch + 1}: validation MAE {mae:.2f} years")
        if mae < best:
            best = mae
            torch.save(model.state_dict(), path)
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    result = f"Age test MAE: {error(model, test):.2f} years"
    print(result)
    (ROOT / "outputs/results/age_test.txt").write_text(result)


if __name__ == "__main__":
    main()
