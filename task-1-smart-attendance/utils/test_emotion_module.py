"""
test_emotion_module.py
Checks the EmotionDetector: error handling, loading and predicting.
It does NOT judge accuracy (that is the training report's job).

Run from the project root, after training:
    python -m utils.test_emotion_module
"""

import copy
import tempfile
from pathlib import Path

import cv2
import numpy as np

from config.settings import load_settings, resolve_path
from core.emotion_detector import (
    EmotionDetector,
    EmotionModelLoadError,
    EmotionModelNotFoundError,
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


def main() -> int:
    results = []
    settings = load_settings()

    # ---- error handling, using a temporary (empty) location ----
    with tempfile.TemporaryDirectory() as temp:
        temp_settings = copy.deepcopy(settings)
        temp_settings["paths"]["emotion_model"] = str(Path(temp) / "e.keras")
        detector = EmotionDetector(temp_settings)
        results.append(check("Missing model raises EmotionModelNotFoundError",
                             raises(EmotionModelNotFoundError, detector.load)))

        Path(temp, "e.keras").write_text("not a model")
        Path(temp, "emotion_classes.json").write_text('["a", "b"]')
        results.append(check("Corrupted model raises EmotionModelLoadError",
                             raises(EmotionModelLoadError, detector.load)))

    # ---- the real trained model ----
    real = EmotionDetector(settings)
    if not real.model_path.exists():
        print("[SKIP] No trained model yet. Run training first.")
        return 0 if all(results) else 1

    real.load()
    results.append(check(f"Real model loaded, classes: {real.classes}",
                         real.is_ready and len(real.classes) == 7))

    test_root = resolve_path(settings, "emotion_dataset") / "test"
    print("\nOne test image per class (information only, not a pass/fail):")
    valid = True
    for name in real.classes:
        path = sorted((test_root / name).glob("*"))[0]
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8),
                             cv2.IMREAD_GRAYSCALE)
        result = real.predict(image)
        total = sum(result.probabilities.values())
        valid &= (result.label in real.classes
                  and 0.0 <= result.confidence <= 1.0
                  and abs(total - 1.0) < 1e-3)
        print(f"  actual {name:<9} -> predicted {result.label:<9} "
              f"({result.confidence * 100:.0f}% confident)")
    results.append(check("Predictions are valid (known label, probabilities sum to 1)",
                         valid))

    big = np.random.default_rng(0).integers(0, 256, (200, 200), dtype=np.uint8)
    results.append(check("A 200x200 face is resized and predicted",
                         real.predict(big).label in real.classes))

    print()
    if all(results):
        print("Emotion detector module is working.")
        return 0
    print("Some checks failed. Fix the FAIL lines above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())