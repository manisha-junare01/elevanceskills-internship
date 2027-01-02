"""Read ages from UTKFace file names (age_gender_race_date.jpg). Only the age is used."""
import random

from common import ROOT, read_image, write_split
from utils import path

data = path("age_data")
rows = []
for file in sorted(data.rglob("*.jpg")):
    try:
        age = int(file.name.split("_")[0])
        read_image(file)
    except ValueError:
        print("Skipped:", file.name)
        continue
    if 0 <= age <= 116:
        rows.append((file.relative_to(ROOT).as_posix(), age))
if len(rows) < 10:
    raise SystemExit(f"Not enough UTKFace images found in {data}")
random.seed(42)
random.shuffle(rows)
a, b = int(0.8 * len(rows)), int(0.9 * len(rows))
for split, part in (("train", rows[:a]), ("val", rows[a:b]), ("test", rows[b:])):
    write_split(data / f"{split}.csv", part)
