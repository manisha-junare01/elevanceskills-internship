"""
camera.py
Safe webcam access. The camera is always released, even after errors.

Usage:
    with Camera(0) as camera:
        frame = camera.read()
"""

import logging
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraError(Exception):
    """Raised when the webcam cannot be opened or read."""


class Camera:
    def __init__(self, index: int = 0, mirror: bool = True) -> None:
        self.index = index
        self.mirror = mirror
        self._capture: Optional[cv2.VideoCapture] = None

    @property
    def is_open(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    def open(self) -> None:
        """Open the webcam (CAP_DSHOW is faster and more reliable on Windows)."""
        capture = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not capture.isOpened():
            capture.release()
            raise CameraError(
                f"Could not open camera {self.index}. Close other apps that "
                "use the camera (Zoom, Teams, Camera) and check Windows "
                "camera privacy settings."
            )
        self._capture = capture
        logger.info("Camera %s opened", self.index)

    def read(self) -> np.ndarray:
        """Return one BGR frame. Raises CameraError if none arrives."""
        if self._capture is None:
            raise CameraError("Camera is not open.")
        success, frame = self._capture.read()
        if not success or frame is None:
            raise CameraError("Camera opened but returned no frame.")
        if self.mirror:
            frame = cv2.flip(frame, 1)
        return frame

    def release(self) -> None:
        """Free the camera. Safe to call more than once."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None
            logger.info("Camera %s released", self.index)

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.release()