import urllib.request

import cv2
import numpy as np

from src.utils import ROOT

URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
       "face_detection_yunet/face_detection_yunet_2023mar.onnx")


class FaceDetector:
    """Pretrained OpenCV YuNet: face box plus eye positions."""

    def __init__(self, config):
        path = ROOT / config["face_weights"]
        if not path.exists() or path.stat().st_size < 100_000:
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(URL, path)
        self.model = cv2.FaceDetectorYN.create(str(path), "", (320, 320),
                                               config["face_confidence"])

    def detect(self, image):
        self.model.setInputSize((image.shape[1], image.shape[0]))
        _, faces = self.model.detect(image)
        return [] if faces is None else list(faces)


def crop(image, x1, y1, x2, y2):
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(image.shape[1], int(x2)), min(image.shape[0], int(y2))
    return image[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else None


def eye_distance(face):
    return float(np.linalg.norm(face[4:6] - face[6:8]))


def eye_crops(image, face):
    half = 0.3 * eye_distance(face)
    crops = [crop(image, x - half, y - half, x + half, y + half)
             for x, y in (face[4:6], face[6:8])]
    return [c for c in crops if c is not None]


def face_crop(image, face, margin=0.2):
    x, y, w, h = face[:4]
    return crop(image, x - margin * w, y - margin * h,
                x + (1 + margin) * w, y + (1 + margin) * h)
