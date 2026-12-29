"""
emotion_detector.py
Loads the trained emotion CNN and predicts the emotion of a face.

Input: a grayscale face image (any size, it is resized to 48x48).
No histogram equalization here: the model was trained on plain FER-2013
pixels, and the /255 normalization is built into the model itself.

TensorFlow is imported inside load() so the GUI starts quickly.
"""

import json
import logging
from dataclasses import dataclass
from typing import Dict, List

import cv2
import numpy as np

from config.settings import resolve_path

logger = logging.getLogger(__name__)


class EmotionModelNotFoundError(Exception):
    """The trained emotion model files do not exist yet."""


class EmotionModelLoadError(Exception):
    """The emotion model exists but could not be loaded."""


@dataclass
class EmotionResult:
    label: str
    confidence: float              # 0.0 to 1.0
    probabilities: Dict[str, float]


class EmotionDetector:
    def __init__(self, settings: dict) -> None:
        self.image_size: int = settings["emotion"]["image_size"]
        self.model_path = resolve_path(settings, "emotion_model")
        self.class_path = self.model_path.parent / "emotion_classes.json"
        self._model = None
        self._classes: List[str] = []

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    @property
    def classes(self) -> List[str]:
        return list(self._classes)

    def load(self) -> None:
        if not self.model_path.exists() or not self.class_path.exists():
            raise EmotionModelNotFoundError(
                "Emotion model files not found. Train it first "
                "(python -m training.train_emotion_model)."
            )
        try:
            import tensorflow as tf

            model = tf.keras.models.load_model(str(self.model_path),
                                               compile=False)
            with open(self.class_path, "r", encoding="utf-8") as file:
                classes = json.load(file)
            expected_input = (None, self.image_size, self.image_size, 1)
            if tuple(model.input_shape) != expected_input:
                raise ValueError(f"unexpected input shape {model.input_shape}")
            if model.output_shape[-1] != len(classes):
                raise ValueError("class list does not match the model output")
        except Exception as error:  # noqa: BLE001 - TF/JSON/shape errors
            raise EmotionModelLoadError(
                f"Could not load the emotion model: {error}. "
                "Try training it again."
            ) from error
        self._model = model
        self._classes = classes
        logger.info("Emotion model loaded (%d classes)", len(classes))

    def predict(self, gray_face: np.ndarray) -> EmotionResult:
        if self._model is None:
            raise EmotionModelNotFoundError(
                "No emotion model is loaded. Call load() first."
            )
        if gray_face.ndim != 2:
            raise ValueError("Face image must be grayscale (2-D).")
        if gray_face.shape != (self.image_size, self.image_size):
            gray_face = cv2.resize(gray_face,
                                   (self.image_size, self.image_size),
                                   interpolation=cv2.INTER_AREA)
        batch = gray_face.astype("float32").reshape(
            1, self.image_size, self.image_size, 1)
        probabilities = self._model(batch, training=False).numpy()[0]
        best = int(np.argmax(probabilities))
        return EmotionResult(
            label=self._classes[best],
            confidence=float(probabilities[best]),
            probabilities={name: float(p)
                           for name, p in zip(self._classes, probabilities)},
        )