import torch

from gesture_classifier import load_model
from hand_detector import letter_features, sequence_features
from utils import load_config


class SignPredictor:
    """Uses our trained weights. Returns (label or None, confidence)."""

    def __init__(self):
        self.settings = load_config()["prediction"]
        self.models = {}

    def _predict(self, task, features):
        if task not in self.models:
            self.models[task] = load_model(task)
        model, labels = self.models[task]
        with torch.no_grad():
            scores = torch.softmax(model(torch.from_numpy(features)[None]), dim=1)[0]
        confidence, index = scores.max(dim=0)
        threshold = self.settings[f"{task[:-1]}_threshold"]
        label = labels[int(index)] if float(confidence) >= threshold else None
        return label, float(confidence)

    def letter(self, frame):
        return self._predict("letters", letter_features(frame))

    def word(self, frames):
        return self._predict(
            "words", sequence_features(frames, self.settings["sequence_length"]))
