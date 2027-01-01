import cv2
import torch
from PIL import Image

from src.utils import DEVICE, EYE_TRANSFORM, load_trained


class DrowsinessClassifier:
    """Your trained model. Class 0 = awake (open), 1 = sleeping (closed)."""

    def __init__(self, config):
        self.model = load_trained(config["drowsiness_weights"], 2)
        self.threshold = config["sleep_threshold"]

    @torch.inference_mode()
    def predict(self, eyes):
        if not eyes:
            return "UNKNOWN"
        batch = torch.stack([EYE_TRANSFORM(Image.fromarray(
            cv2.cvtColor(eye, cv2.COLOR_BGR2RGB))) for eye in eyes]).to(DEVICE)
        closed = self.model(batch).softmax(1)[:, 1].mean().item()
        return "SLEEPING" if closed >= self.threshold else "AWAKE"
