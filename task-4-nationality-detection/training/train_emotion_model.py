import argparse

import torch
from torch import nn

from common import loader
from utils import CONFIG, DEVICE, EMOTIONS, emotion_model, emotion_tensor, path

settings = CONFIG["emotion"]
parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=settings["epochs"])
args = parser.parse_args()

torch.manual_seed(42)
train = loader(path("emotion_data"), "train", emotion_tensor, settings["batch_size"], True)
val = loader(path("emotion_data"), "val", emotion_tensor, settings["batch_size"])
counts = torch.bincount(torch.tensor([int(r[1]) for r in train.dataset.rows]), minlength=len(EMOTIONS))
weights = (counts.sum() / counts.clamp(min=1)).sqrt()  # helps rare classes such as disgust
loss_fn = nn.CrossEntropyLoss(weight=(weights / weights.mean()).to(DEVICE))
model = emotion_model().to(DEVICE)
optimiser = torch.optim.Adam(model.parameters(), lr=settings["lr"])
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, "max", factor=0.5, patience=3)
best = -1.0
path("emotion_weights").parent.mkdir(parents=True, exist_ok=True)
for epoch in range(args.epochs):
    model.train()
    for images, labels in train:
        optimiser.zero_grad()
        loss = loss_fn(model(images.to(DEVICE)), labels.to(DEVICE))
        loss.backward()
        optimiser.step()
    model.eval()
    with torch.no_grad():
        correct = sum((model(x.to(DEVICE)).argmax(1).cpu() == y).sum().item() for x, y in val)
    accuracy = correct / len(val.dataset)
    scheduler.step(accuracy)
    print(f"Epoch {epoch + 1}/{args.epochs}  loss {loss.item():.3f}  val accuracy {accuracy:.3f}")
    if accuracy > best:
        best = accuracy
        torch.save(model.state_dict(), path("emotion_weights"))
        print("  saved best model")
