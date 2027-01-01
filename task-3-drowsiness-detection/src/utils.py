from pathlib import Path

import torch
import yaml
from torch import nn
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
EYE_TRANSFORM = transforms.Compose([
    transforms.Grayscale(3), transforms.Resize((96, 96)),
    transforms.ToTensor(), NORMALIZE])
AGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(), NORMALIZE])


def load_config():
    with open(ROOT / "config.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def build_model(outputs, pretrained=False):
    """MobileNetV3-Small with a new final layer."""
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, outputs)
    return model


def load_trained(path, outputs):
    path = ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Train this model first (see README).")
    model = build_model(outputs)
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    return model.to(DEVICE).eval()
