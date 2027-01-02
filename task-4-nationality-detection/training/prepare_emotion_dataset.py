"""Verify FER-2013 folders and create train/val/test CSV files."""
import random

from common import ROOT, read_image, write_split
from utils import EMOTIONS, path

data = path("emotion_data")


def collect(split, label, name):
    rows = []
    for file in sorted((data / split / name).glob("*.*")):
        try:
            read_image(file)
            rows.append((file.relative_to(ROOT).as_posix(), label))
        except ValueError as error:
            print("Skipped:", error)
    if not rows:
        raise SystemExit(f"No images in {data / split / name}. Check the extraction step.")
    return rows


random.seed(42)
train, val, test = [], [], []
for label, name in enumerate(EMOTIONS):
    rows = collect("train", label, name)
    random.shuffle(rows)
    cut = int(0.9 * len(rows))
    train += rows[:cut]
    val += rows[cut:]
    test += collect("test", label, name)
for split, rows in (("train", train), ("val", val), ("test", test)):
    write_split(data / f"{split}.csv", rows)
