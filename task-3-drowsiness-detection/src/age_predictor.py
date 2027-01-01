import cv2
import torch
from PIL import Image

from src.utils import AGE_TRANSFORM, DEVICE, load_trained


class AgePredictor:
    """Your trained regression model (UTKFace)."""

    def __init__(self, config):
        self.model = load_trained(config["age_weights"], 1)

    @torch.inference_mode()
    def predict(self, face):
        if face is None:
            return None
        image = Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
        value = self.model(AGE_TRANSFORM(image).unsqueeze(0).to(DEVICE)).item()
        return int(round(min(max(value * 100, 0), 116)))
