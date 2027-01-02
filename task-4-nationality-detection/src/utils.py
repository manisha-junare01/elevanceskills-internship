"""Shared paths, configuration, models and preprocessing (used for training AND prediction)."""
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch import nn
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def path(key):
    return ROOT / CONFIG["paths"][key]


def read_image(file):
    """Read an image; works with non-English Windows paths."""
    data = np.fromfile(str(file), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Cannot read image: {file}")
    return image


def emotion_tensor(bgr):
    """48x48 grayscale, scaled to -1..1."""
    gray = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (48, 48))
    return torch.from_numpy((gray.astype(np.float32) / 255 - 0.5) / 0.5)[None]


def age_tensor(bgr):
    """224x224 RGB with ImageNet normalisation."""
    rgb = cv2.cvtColor(cv2.resize(bgr, (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    rgb = (rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32))


def emotion_model():
    def block(i, o):
        return nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
            nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25))

    return nn.Sequential(
        block(1, 64), block(64, 128), block(128, 256), nn.Flatten(),
        nn.Linear(256 * 6 * 6, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, len(EMOTIONS)))


def age_model(pretrained=False):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def load_weights(model, file):
    if not file.exists():
        raise FileNotFoundError(f"Model not trained yet: {file.name} is missing (see README).")
    model.load_state_dict(torch.load(file, map_location=DEVICE, weights_only=True))
    return model.to(DEVICE).eval()
