"""
face_detector.py
Face detection with OpenCV's Haar Cascade, plus a helper that crops a
detected face into the fixed-size grayscale image used for training.

Haar Cascade idea: the image is scanned with small windows. A chain of
simple light/dark pattern tests (eyes darker than cheeks, etc.) quickly
rejects windows that are not faces. It is fast, but works best on
frontal, well-lit faces.
"""

import logging
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# A face box is (x, y, width, height) in pixels
FaceBox = Tuple[int, int, int, int]


class FaceDetector:
    def __init__(
        self,
        scale_factor: float = 1.2,
        min_neighbors: int = 5,
        min_face_size: int = 80,
    ) -> None:
        cascade_path = (
            Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        )
        self._cascade = cv2.CascadeClassifier(str(cascade_path))
        if self._cascade.empty():
            raise RuntimeError(f"Could not load Haar cascade: {cascade_path}")
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_face_size = min_face_size

    @classmethod
    def from_settings(cls, settings: dict) -> "FaceDetector":
        options = settings["face_detection"]
        return cls(
            scale_factor=options["scale_factor"],
            min_neighbors=options["min_neighbors"],
            min_face_size=options["min_face_size"],
        )

    def detect(self, frame_bgr: np.ndarray) -> List[FaceBox]:
        """Return all face boxes in the frame, largest face first."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        # Equalizing brightness helps detection in uneven lighting
        gray = cv2.equalizeHist(gray)
        found = self._cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=(self.min_face_size, self.min_face_size),
        )
        boxes = [tuple(int(v) for v in box) for box in found]
        boxes.sort(key=lambda box: box[2] * box[3], reverse=True)
        return boxes


def crop_face(frame_bgr: np.ndarray, box: FaceBox, size: int) -> np.ndarray:
    """Crop the face, convert to grayscale and resize to size x size."""
    x, y, w, h = box
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    face = gray[max(y, 0): y + h, max(x, 0): x + w]
    if face.size == 0:
        raise ValueError("Face box is outside the frame.")
    return cv2.resize(face, (size, size), interpolation=cv2.INTER_AREA)