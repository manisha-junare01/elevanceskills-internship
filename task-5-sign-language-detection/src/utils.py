import urllib.request
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "models" / "saved_weights"
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/1/hand_landmarker.task")
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_TYPES = {".mp4", ".mov", ".avi", ".mkv"}


def load_config():
    with open(ROOT / "config.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def read_image(path):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def save_image(path, image):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(Path(path).suffix, image)[1].tofile(str(path))


def hand_model_bytes():
    """Download MediaPipe's pretrained hand landmark model once."""
    path = ROOT / "models" / "hand_landmarker.task"
    if not path.exists():
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(HAND_MODEL_URL, partial)
        partial.replace(path)
    return path.read_bytes()
