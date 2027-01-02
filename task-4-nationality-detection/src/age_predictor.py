import torch

from utils import DEVICE, age_model, age_tensor, load_weights, path


class AgePredictor:
    def __init__(self):
        self.model = load_weights(age_model(), path("age_weights"))

    def predict(self, face):
        with torch.no_grad():
            age = self.model(age_tensor(face)[None].to(DEVICE)).item()
        return int(round(min(max(age, 0), 116)))
