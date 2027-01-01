"""Transfer learning: ImageNet MobileNetV3-Small, head first, then fine-tune all."""
import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.utils import DEVICE, EYE_TRANSFORM, ROOT, build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    data = ROOT / "dataset" / "drowsiness"
    augment = transforms.Compose([transforms.RandomRotation(10),
                                  transforms.ColorJitter(0.4, 0.4), EYE_TRANSFORM])
    train = datasets.ImageFolder(data / "train", augment)
    val = datasets.ImageFolder(data / "val", EYE_TRANSFORM)
    if train.classes != ["awake", "sleeping"]:
        raise SystemExit("Expected folders awake and sleeping.")
    train_loader = DataLoader(train, args.batch, shuffle=True)
    val_loader = DataLoader(val, args.batch)
    model = build_model(2, pretrained=True).to(DEVICE)
    totals = torch.bincount(torch.tensor(train.targets), minlength=2).float()
    loss_fn = nn.CrossEntropyLoss(weight=(totals.sum() / (2 * totals)).to(DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    best = 0.0
    for epoch in range(args.epochs):
        frozen = epoch < 2
        for p in model.features.parameters():
            p.requires_grad = not frozen
        model.train()
        if frozen:
            model.features.eval()
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss_fn(model(images.to(DEVICE)), labels.to(DEVICE)).backward()
            optimizer.step()
        model.eval()
        correct = torch.zeros(2)
        seen = torch.zeros(2)
        with torch.inference_mode():
            for images, labels in val_loader:
                predicted = model(images.to(DEVICE)).argmax(1).cpu()
                for c in range(2):
                    seen[c] += (labels == c).sum()
                    correct[c] += ((labels == c) & (predicted == c)).sum()
        score = (correct / seen.clamp(min=1)).mean().item()
        print(f"epoch {epoch + 1}: validation balanced accuracy {score:.4f}")
        if score > best:
            best = score
            torch.save(model.state_dict(), ROOT / "models/saved_weights/drowsiness.pt")


if __name__ == "__main__":
    main()
