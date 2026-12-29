"""
check_emotion_dataset.py
Checks that the FER-2013 image folders are in place and readable.

Run from the project root:
    python -m utils.check_emotion_dataset
"""

import random

import cv2
import numpy as np

from config.settings import load_settings, resolve_path

EXPECTED_CLASSES = ["angry", "disgust", "fear", "happy",
                    "neutral", "sad", "surprise"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SAMPLE_SIZE = 20


def main() -> int:
    root = resolve_path(load_settings(), "emotion_dataset")
    print(f"Looking in: {root}")
    all_ok = True

    for split in ("train", "test"):
        folder = root / split
        if not folder.is_dir():
            print(f"[FAIL] Folder missing: {folder}")
            all_ok = False
            continue

        print(f"\n{split}:")
        found = sorted(p.name for p in folder.iterdir() if p.is_dir())
        missing = [c for c in EXPECTED_CLASSES if c not in found]
        extra = [c for c in found if c not in EXPECTED_CLASSES]
        if missing:
            print(f"[FAIL] Missing class folders: {missing}")
            all_ok = False
        if extra:
            print(f"[WARN] Unexpected folders: {extra}")

        all_files = []
        for name in EXPECTED_CLASSES:
            class_dir = folder / name
            files = ([p for p in class_dir.iterdir()
                      if p.suffix.lower() in IMAGE_EXTENSIONS]
                     if class_dir.is_dir() else [])
            all_files += files
            print(f"  {name:<9} {len(files):>6} images")
        print(f"  {'total':<9} {len(all_files):>6} images")

        # Read a random sample to confirm images open and are 48x48
        random.seed(0)
        sample = random.sample(all_files, min(SAMPLE_SIZE, len(all_files)))
        bad = 0
        for path in sample:
            image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8),
                                 cv2.IMREAD_GRAYSCALE)
            if image is None or image.shape != (48, 48):
                bad += 1
        if sample and bad == 0:
            print(f"[PASS] {len(sample)} sampled images are readable 48x48")
        elif sample:
            print(f"[FAIL] {bad} of {len(sample)} sampled images are not 48x48 "
                  "or unreadable")
            all_ok = False

    print()
    if all_ok:
        print("Emotion dataset looks ready.")
        return 0
    print("Fix the FAIL lines above, then run this check again.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())