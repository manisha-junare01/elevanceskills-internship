"""
face_recognizer.py
Face recognition with LBPH (Local Binary Patterns Histograms).

How LBPH works:
  1. For every pixel, compare it with its 8 neighbours (1 if the neighbour
     is brighter or equal, else 0) -> an 8-bit pattern per pixel.
  2. Split the face into an 8x8 grid and count the patterns in each cell
     (a histogram per cell).
  3. Join all histograms -> one feature vector per image.
  4. To recognize: compute the vector of the new face and find the closest
     stored vector. The DISTANCE says how different they are:
     LOWER distance = BETTER match.
  5. If the distance is above our threshold, the face is "Unknown".
"""

import json
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config.settings import resolve_path

logger = logging.getLogger(__name__)


class ModelNotFoundError(Exception):
    """The trained model or label file does not exist yet."""


class ModelLoadError(Exception):
    """The model file exists but could not be loaded."""


@dataclass
class RecognitionResult:
    student_id: Optional[str]  # None means Unknown
    distance: float            # lower = better match
    nearest_id: Optional[str]  # closest student even if rejected


class FaceRecognizer:
    # LBPH settings (OpenCV defaults)
    RADIUS = 1
    NEIGHBORS = 8
    GRID_X = 8
    GRID_Y = 8

    def __init__(self, settings: dict) -> None:
        self.image_size: int = settings["face_recognition"]["image_size"]
        self.threshold: float = float(
            settings["face_recognition"]["confidence_threshold"]
        )
        self.model_path = resolve_path(settings, "face_model")
        self.label_path = resolve_path(settings, "label_map")
        self._model = None
        self._labels: Dict[int, str] = {}

    # ---------- state ----------
    @property
    def is_ready(self) -> bool:
        return self._model is not None

    @property
    def student_ids(self) -> List[str]:
        return [self._labels[i] for i in sorted(self._labels)]

    def _require_model(self) -> None:
        if self._model is None:
            raise ModelNotFoundError(
                "No face model is loaded. Train it first "
                "(python -m training.train_face_model)."
            )

    # ---------- preprocessing ----------
    def _prepare(self, gray_face: np.ndarray) -> np.ndarray:
        """Same steps for training and recognition: size + brightness."""
        if gray_face.ndim != 2:
            raise ValueError("Face image must be grayscale (2-D).")
        if gray_face.shape != (self.image_size, self.image_size):
            gray_face = cv2.resize(
                gray_face, (self.image_size, self.image_size),
                interpolation=cv2.INTER_AREA,
            )
        return cv2.equalizeHist(gray_face)

    # ---------- training ----------
    def fit(self, images: Sequence[np.ndarray],
            student_ids: Sequence[str]) -> None:
        """Train on grayscale face images with one student id per image."""
        if len(images) == 0 or len(images) != len(student_ids):
            raise ValueError("Need the same, non-zero number of images and ids.")

        unique_ids = sorted(set(student_ids))
        index = {sid: i for i, sid in enumerate(unique_ids)}
        labels = np.array([index[sid] for sid in student_ids], dtype=np.int32)
        prepared = [self._prepare(image) for image in images]

        model = cv2.face.LBPHFaceRecognizer_create(
            radius=self.RADIUS, neighbors=self.NEIGHBORS,
            grid_x=self.GRID_X, grid_y=self.GRID_Y,
        )
        model.train(prepared, labels)
        self._model = model
        self._labels = {i: sid for sid, i in index.items()}
        logger.info("Trained LBPH on %d images, %d students",
                    len(images), len(unique_ids))

    # ---------- save / load ----------
    def save(self) -> None:
        self._require_model()
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self._model.write(str(self.model_path))
        with open(self.label_path, "w", encoding="utf-8") as file:
            json.dump({str(i): sid for i, sid in self._labels.items()},
                      file, indent=2)
        logger.info("Face model saved to %s", self.model_path)

    def load(self) -> None:
        if not self.model_path.exists() or not self.label_path.exists():
            raise ModelNotFoundError(
                "Face model files not found. Train the model first "
                "(python -m training.train_face_model)."
            )
        try:
            model = cv2.face.LBPHFaceRecognizer_create()
            model.read(str(self.model_path))
            if len(model.getLabels()) == 0:
                raise ModelLoadError("Model file contains no training data.")
            with open(self.label_path, "r", encoding="utf-8") as file:
                labels = {int(k): v for k, v in json.load(file).items()}
        except ModelLoadError:
            raise
        except Exception as error:  # noqa: BLE001 - cv2.error, JSON errors...
            raise ModelLoadError(
                f"Could not load the face model: {error}. "
                "Try training it again."
            ) from error
        self._model = model
        self._labels = labels
        logger.info("Face model loaded (%d students)", len(labels))

    # ---------- prediction ----------
    def predict_raw(self, gray_face: np.ndarray) -> Tuple[str, float]:
        """Nearest student and distance, WITHOUT applying the threshold."""
        self._require_model()
        label, distance = self._model.predict(self._prepare(gray_face))
        return self._labels[int(label)], float(distance)

    def recognize(self, gray_face: np.ndarray) -> RecognitionResult:
        """Nearest student, or Unknown if the distance exceeds the threshold."""
        nearest, distance = self.predict_raw(gray_face)
        accepted = distance <= self.threshold
        return RecognitionResult(nearest if accepted else None,
                                 distance, nearest)