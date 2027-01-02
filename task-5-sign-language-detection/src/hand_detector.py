"""Hand landmarks (pretrained MediaPipe) and the features our models learn from."""
import threading

import cv2
import mediapipe as mp
import numpy as np

from utils import hand_model_bytes

FRAME_SIZE = 130  # 2 hands x 21 points x 3 values, plus 2 wrist positions (x, y)
LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9),
         (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
         (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


class HandDetector:
    def __init__(self):
        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=hand_model_bytes()),
            running_mode=vision.RunningMode.IMAGE, num_hands=2)
        self.model = vision.HandLandmarker.create_from_options(options)
        self.lock = threading.Lock()

    def detect(self, image):
        """Return a list of (side, 21x3 points) for a BGR image.

        A hand that fills the picture is often missed, so if nothing is found
        we add a border around the image and try once more.
        """
        hands = self._run(image)
        if hands:
            return hands
        height, width = image.shape[:2]
        pad = max(height, width) // 2
        bigger = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        big_height, big_width = bigger.shape[:2]
        # Convert the points back to positions in the original image
        return [(side, (points * [big_width, big_height, big_width] - [pad, pad, 0])
                 / [width, height, width])
                for side, points in self._run(bigger)]

    def _run(self, image):
        rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        with self.lock:
            result = self.model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        return [(sides[0].category_name, np.array([[p.x, p.y, p.z] for p in points]))
                for points, sides in zip(result.hand_landmarks, result.handedness)]


def frame_features(hands, width, height):
    """Fixed-size vector for one frame. Each hand shape is centred and scaled."""
    vector = np.zeros(FRAME_SIZE, dtype=np.float32)
    used = set()
    for side, points in hands[:2]:
        slot = 0 if side == "Left" else 1
        if slot in used:
            slot = 1 - slot
        used.add(slot)
        pixels = points * [width, height, width]
        shape = pixels - pixels[0]
        shape /= np.abs(shape).max() or 1
        vector[slot * 63:slot * 63 + 63] = shape.ravel()
        vector[126 + slot * 2:128 + slot * 2] = points[0, :2]
    return vector


def letter_features(frame):
    """Hand shapes plus the offset between the two wrists."""
    left, right = frame[126:128], frame[128:130]
    both = left.any() and right.any()
    offset = right - left if both else np.zeros(2, dtype=np.float32)
    return np.concatenate([frame[:126], offset]).astype(np.float32)


def sequence_features(frames, length):
    """Resample frames to a fixed length; wrist positions become relative movement."""
    frames = np.asarray(frames, dtype=np.float32)
    frames = frames[np.linspace(0, len(frames) - 1, length).round().astype(int)].copy()
    wrists = frames[:, 126:].reshape(length, 2, 2)
    present = wrists.any(axis=2)
    if present.any():
        wrists[present] -= wrists[present].mean(axis=0)
    return frames


def draw_hands(image, hands):
    output = image.copy()
    height, width = output.shape[:2]
    for _, points in hands:
        pixels = [(int(x * width), int(y * height)) for x, y, _ in points]
        for a, b in LINKS:
            cv2.line(output, pixels[a], pixels[b], (0, 200, 0), 2)
        for point in pixels:
            cv2.circle(output, point, 4, (0, 0, 255), -1)
        xs, ys = zip(*pixels)
        cv2.rectangle(output, (min(xs) - 10, min(ys) - 10),
                      (max(xs) + 10, max(ys) + 10), (255, 160, 0), 2)
    return output