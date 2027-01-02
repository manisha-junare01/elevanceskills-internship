"""The two networks trained in this project."""
import torch
from torch import nn

from utils import WEIGHTS


class LetterNet(nn.Module):
    """Classifies one static hand shape (letters)."""

    def __init__(self, classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(128, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, classes))

    def forward(self, x):
        return self.layers(x)


class WordNet(nn.Module):
    """LSTM that classifies a movement (words)."""

    def __init__(self, classes):
        super().__init__()
        self.lstm = nn.LSTM(130, 96, num_layers=2, batch_first=True, dropout=0.3)
        self.output = nn.Linear(96, classes)

    def forward(self, x):
        states, _ = self.lstm(x)
        return self.output(states.mean(dim=1))


NETWORKS = {"letters": LetterNet, "words": WordNet}


def save_model(task, model, labels):
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    torch.save({"labels": labels, "state": model.state_dict()}, WEIGHTS / f"{task}.pt")


def load_model(task):
    path = WEIGHTS / f"{task}.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"No trained {task} model.\nRun: python training/train_model.py --task {task}")
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = NETWORKS[task](len(data["labels"]))
    model.load_state_dict(data["state"])
    model.eval()
    return model, data["labels"]
