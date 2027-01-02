"""Turn images and videos into landmark features, split 70/15/15 by file.

python training/extract_landmarks.py --task letters
python training/extract_landmarks.py --task words
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import cv2
import numpy as np

from hand_detector import HandDetector, frame_features, letter_features, sequence_features
from utils import IMAGE_TYPES, ROOT, VIDEO_TYPES, load_config, read_image

SPLITS = ("train", "validation", "test")


def video_frames(detector, path):
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        success, frame = capture.read()
        if not success:
            break
        height, width = frame.shape[:2]
        if width > 640:
            frame = cv2.resize(frame, (640, int(height * 640 / width)))
        hands = detector.detect(frame)
        if hands:
            frames.append(frame_features(hands, frame.shape[1], frame.shape[0]))
    capture.release()
    return frames


def features(detector, path, task, length):
    if task == "letters":
        image = read_image(path)
        hands = detector.detect(image)
        if not hands:
            return None
        return letter_features(frame_features(hands, image.shape[1], image.shape[0]))
    frames = np.load(path) if path.suffix == ".npy" else video_frames(detector, path)
    return sequence_features(frames, length) if len(frames) >= 8 else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["letters", "words"], required=True)
    task = parser.parse_args().task
    config = load_config()
    types = IMAGE_TYPES if task == "letters" else VIDEO_TYPES | {".npy"}
    folders = sorted(p for p in (ROOT / "dataset" / "raw" / task).glob("*") if p.is_dir())
    detector = HandDetector()
    data = {split: ([], []) for split in SPLITS}
    labels = []
    for folder in folders:
        files = sorted(f for f in folder.iterdir() if f.suffix.lower() in types)
        random.Random(42).shuffle(files)
        if task == "letters":
            files = files[:config["training"]["letter_images_per_class"]]
        found = []
        for file in files:
            try:
                item = features(detector, file, task, config["prediction"]["sequence_length"])
            except (ValueError, OSError) as error:
                print(f"Skipped {file.name}: {error}")
                continue
            if item is not None:
                found.append(item)
        print(f"{folder.name}: {len(found)} of {len(files)} usable", flush=True)
        if len(found) < 5:
            print("  skipped: needs at least 5 usable samples")
            continue
        class_id = len(labels)
        labels.append(folder.name)
        held = max(1, round(len(found) * 0.15))
        parts = {"validation": found[:held], "test": found[held:2 * held],
                 "train": found[2 * held:]}
        for split, items in parts.items():
            data[split][0].extend(items)
            data[split][1].extend([class_id] * len(items))
    if len(labels) < 2:
        sys.exit("Need at least 2 classes with data in dataset/raw.")
    for split, (x, y) in data.items():
        target = ROOT / "dataset" / split / f"{task}.npz"
        np.savez_compressed(target, x=np.array(x, np.float32), y=np.array(y),
                            labels=np.array(labels))
        print(f"{split}: {len(y)} samples -> {target}")


if __name__ == "__main__":
    main()
