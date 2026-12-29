"""
test_recognizer_module.py
Tests FaceRecognizer with synthetic patterns (no webcam, no real data).

Run from the project root:
    python -m utils.test_recognizer_module
"""

import copy
import tempfile
from pathlib import Path

import numpy as np

from config.settings import load_settings
from core.face_recognizer import (
    FaceRecognizer,
    ModelLoadError,
    ModelNotFoundError,
)


def check(label: str, condition: bool) -> bool:
    print(f"[{'PASS' if condition else 'FAIL'}] {label}")
    return bool(condition)


def raises(error_type, function) -> bool:
    try:
        function()
    except error_type:
        return True
    return False


def make_patterns(size: int = 200) -> dict:
    """Three clearly different textures standing in for three 'students'."""
    rows, cols = np.indices((size, size))
    return {
        "Student_A": ((rows // 8) % 2 * 200).astype(np.uint8),            # horizontal stripes
        "Student_B": ((cols // 8) % 2 * 200).astype(np.uint8),            # vertical stripes
        "Student_C": (((rows // 8 + cols // 8) % 2) * 200).astype(np.uint8),  # checkerboard
    }


def noisy(base: np.ndarray, rng) -> np.ndarray:
    noise = rng.normal(0, 8, base.shape)
    return np.clip(base.astype(float) + 40 + noise, 0, 255).astype(np.uint8)


def main() -> int:
    results = []
    rng = np.random.default_rng(1)
    patterns = make_patterns()

    with tempfile.TemporaryDirectory() as temp:
        settings = copy.deepcopy(load_settings())
        settings["paths"]["face_model"] = str(Path(temp) / "face.yml")
        settings["paths"]["label_map"] = str(Path(temp) / "labels.json")

        recognizer = FaceRecognizer(settings)
        results.append(check("predict before training raises ModelNotFoundError",
                             raises(ModelNotFoundError,
                                    lambda: recognizer.predict_raw(patterns["Student_A"]))))
        results.append(check("load with no files raises ModelNotFoundError",
                             raises(ModelNotFoundError, recognizer.load)))

        images, ids = [], []
        for student_id, base in patterns.items():
            for _ in range(15):
                images.append(noisy(base, rng))
                ids.append(student_id)
        recognizer.fit(images, ids)

        results.append(check("Fresh noisy samples recognised correctly",
                             all(recognizer.predict_raw(noisy(base, rng))[0] == sid
                                 for sid, base in patterns.items())))

        recognizer.threshold = 1e9
        accepted = recognizer.recognize(noisy(patterns["Student_B"], rng))
        results.append(check("Large threshold accepts the match",
                             accepted.student_id == "Student_B"))
        recognizer.threshold = 0.0
        rejected = recognizer.recognize(noisy(patterns["Student_B"], rng))
        results.append(check("Threshold 0 returns Unknown (None)",
                             rejected.student_id is None
                             and rejected.nearest_id == "Student_B"))

        # save + load round trip
        recognizer.save()
        loaded = FaceRecognizer(settings)
        loaded.load()
        results.append(check("Loaded model gives the same prediction",
                             loaded.predict_raw(noisy(patterns["Student_C"], rng))[0]
                             == "Student_C"))
        results.append(check("Label map restored",
                             loaded.student_ids == sorted(patterns)))

        # corrupted model file
        Path(settings["paths"]["face_model"]).write_text("this is not a model")
        broken = FaceRecognizer(settings)
        results.append(check("Corrupted model raises ModelLoadError",
                             raises(ModelLoadError, broken.load)))

    print()
    if all(results):
        print("Face recognizer module is working.")
        return 0
    print("Some checks failed. Fix the FAIL lines above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())