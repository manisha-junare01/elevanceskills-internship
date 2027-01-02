import torch

from utils import DEVICE, EMOTIONS, emotion_model, emotion_tensor, load_weights, path


class EmotionDetector:
    def __init__(self):
        self.model = load_weights(emotion_model(), path("emotion_weights"))

    def predict(self, face):
        """Return (emotion name, confidence 0..1)."""
        with torch.no_grad():
            probs = self.model(emotion_tensor(face)[None].to(DEVICE)).softmax(1)[0]
        index = int(probs.argmax())
        return EMOTIONS[index].title(), float(probs[index])
