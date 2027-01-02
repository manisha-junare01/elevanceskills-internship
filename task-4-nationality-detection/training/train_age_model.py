"""Fine-tune ResNet18 for age, then report test mean absolute error (MAE)."""
import argparse
import json

import torch
from torch import nn

from common import loader
from utils import CONFIG, DEVICE, age_model, age_tensor, load_weights, path

settings = CONFIG["age"]
parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=settings["epochs"])
parser.add_argument("--no-pretrained", action="store_true")
args = parser.parse_args()

torch.manual_seed(42)
data = path("age_data")
train = loader(data, "train", age_tensor, settings["batch_size"], True)
val = loader(data, "val", age_tensor, settings["batch_size"])
test = loader(data, "test", age_tensor, settings["batch_size"])
model = age_model(pretrained=not args.no_pretrained).to(DEVICE)
optimiser = torch.optim.Adam(model.parameters(), lr=settings["lr"])


def mae(net, batches):
    net.eval()
    with torch.no_grad():
        total = sum((net(x.to(DEVICE)).squeeze(1).cpu() - y).abs().sum().item() for x, y in batches)
    return total / len(batches.dataset)


best = float("inf")
path("age_weights").parent.mkdir(parents=True, exist_ok=True)
for epoch in range(args.epochs):
    model.train()
    for images, ages in train:
        optimiser.zero_grad()
        loss = nn.functional.l1_loss(model(images.to(DEVICE)).squeeze(1), ages.float().to(DEVICE))
        loss.backward()
        optimiser.step()
    error = mae(model, val)
    print(f"Epoch {epoch + 1}/{args.epochs}  val MAE {error:.2f} years")
    if error < best:
        best = error
        torch.save(model.state_dict(), path("age_weights"))

result = {"test_mae_years": mae(load_weights(age_model(), path("age_weights")), test)}
path("results").mkdir(parents=True, exist_ok=True)
(path("results") / "age_evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(result)
