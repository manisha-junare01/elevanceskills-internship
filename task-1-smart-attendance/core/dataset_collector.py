"""
dataset_collector.py
Capture logic for collecting a student's face images.

The collector does not open the camera itself. You give it frames, and it
detects the face, checks quality, saves good crops and draws feedback.
That makes it reusable in the terminal tool now and in the GUI later.
"""

import logging
import math
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from core.face_detector import crop_face

logger = logging.getLogger(__name__)

# The poses we ask for. Variation in angle makes recognition more robust.
STAGES = [
    "Look straight at the camera",
    "Turn your head slightly LEFT",
    "Turn your head slightly RIGHT",
    "Tilt your head slightly UP",
    "Tilt your head slightly DOWN",
]

# Starting values. If good-quality frames keep being rejected on your
# camera, adjust these (measured on the 200x200 grayscale face crop).
MIN_SHARPNESS = 40.0
MIN_BRIGHTNESS = 60.0
MAX_BRIGHTNESS = 200.0

GREEN = (0, 255, 0)
RED = (0, 0, 255)
WHITE = (255, 255, 255)


def assess_face_quality(gray_face: np.ndarray) -> Tuple[bool, str]:
    """Return (is_good, message) for a grayscale face crop."""
    brightness = float(gray_face.mean())
    if brightness < MIN_BRIGHTNESS:
        return False, "Too dark - add more light"
    if brightness > MAX_BRIGHTNESS:
        return False, "Too bright - reduce glare"
    # Variance of the Laplacian measures edge detail: blurry = low value
    sharpness = float(cv2.Laplacian(gray_face, cv2.CV_64F).var())
    if sharpness < MIN_SHARPNESS:
        return False, "Image blurry - hold still"
    return True, "Good"


def _put_text(image, text, position, color=WHITE, scale=0.7) -> None:
    """Text with a dark outline so it is readable on any background."""
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, 1, cv2.LINE_AA)


class DatasetCollector:
    def __init__(
        self,
        folder: Path,
        detector,
        target_images: int,
        image_size: int = 200,
        save_interval: float = 0.35,
    ) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.detector = detector
        self.target_images = target_images
        self.image_size = image_size
        self.save_interval = save_interval  # seconds between saved images

        self.per_stage = math.ceil(target_images / len(STAGES))
        self.stage_index = 0
        self.stage_saved = 0
        self.total_saved = 0
        self.waiting_for_next_stage = False
        self._last_save_time = 0.0
        self._next_file_number = len(list(self.folder.glob("*.jpg"))) + 1

    @property
    def done(self) -> bool:
        return self.total_saved >= self.target_images

    @property
    def stage_text(self) -> str:
        return STAGES[min(self.stage_index, len(STAGES) - 1)]

    def next_stage(self) -> None:
        """Move to the next pose (the user presses SPACE)."""
        self.stage_index = min(self.stage_index + 1, len(STAGES) - 1)
        self.stage_saved = 0
        self.waiting_for_next_stage = False

    def _save_image(self, gray_face: np.ndarray) -> None:
        """Save one face crop. Never overwrites an existing file."""
        while True:
            path = self.folder / f"{self.folder.name}_{self._next_file_number:03d}.jpg"
            self._next_file_number += 1
            if not path.exists():
                break
        # imencode + write_bytes works even if the path has special characters
        success, buffer = cv2.imencode(".jpg", gray_face)
        if not success:
            raise IOError("Could not encode face image.")
        path.write_bytes(buffer.tobytes())

        self.total_saved += 1
        self.stage_saved += 1
        self._last_save_time = time.monotonic()
        if not self.done and self.stage_saved >= self.per_stage:
            self.waiting_for_next_stage = True

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, str]:
        """
        Handle one camera frame.
        Returns (annotated frame to display, status message).
        """
        annotated = frame.copy()
        faces: List = self.detector.detect(frame)
        single_face = len(faces) == 1

        for (x, y, w, h) in faces:
            cv2.rectangle(annotated, (x, y), (x + w, y + h),
                          GREEN if single_face else RED, 2)

        if self.done:
            message = "Collection complete"
        elif self.waiting_for_next_stage:
            message = "Stage complete - press SPACE for the next pose"
        elif not faces:
            message = "No face detected"
        elif not single_face:
            message = "Only ONE person in the frame, please"
        else:
            gray_face = crop_face(frame, faces[0], self.image_size)
            good, message = assess_face_quality(gray_face)
            if good:
                if time.monotonic() - self._last_save_time >= self.save_interval:
                    self._save_image(gray_face)
                    message = "Saved"
                else:
                    message = "Good - keep going"

        height = annotated.shape[0]
        _put_text(annotated, self.stage_text, (10, 30), GREEN)
        _put_text(annotated, f"Saved {self.total_saved}/{self.target_images}",
                  (10, 60))
        _put_text(annotated, message, (10, height - 15))
        _put_text(annotated, "Q = quit", (10, height - 45), scale=0.5)
        return annotated, message