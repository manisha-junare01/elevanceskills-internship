"""Download an Open Images V7 animal subset and convert it to YOLO format.

python training/prepare_dataset.py            download, convert and verify
python training/prepare_dataset.py --verify   only check the dataset
"""
import argparse
import csv
import random
import shutil
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from detector_types import Box
from image_processor import draw_detections
from utils import PROJECT_ROOT, load_config, read_image, save_image, write_data_yaml

DATASET = PROJECT_ROOT / "dataset"
# our folder name -> Open Images split name
SPLITS = {"train": "train", "val": "validation", "test": "test"}


# Files already downloaded by the earlier FiftyOne version are reused
CACHE = Path.home() / "fiftyone" / "open-images-v7"
SITE = "https://storage.googleapis.com/openimages"
BOX_URLS = {
    "train": f"{SITE}/v6/oidv6-train-annotations-bbox.csv",
    "validation": f"{SITE}/v5/validation-annotations-bbox.csv",
    "test": f"{SITE}/v5/test-annotations-bbox.csv",
}
CLASS_URL = f"{SITE}/v5/class-descriptions-boxable.csv"
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"


def clear_split(split):
    for kind in ("images", "labels"):
        folder = DATASET / kind / split
        folder.mkdir(parents=True, exist_ok=True)
        for file in folder.iterdir():
            if file.name != ".gitkeep":
                file.unlink()
    (DATASET / "labels" / f"{split}.cache").unlink(missing_ok=True)


def fetch(url, target):
    """Download url to target unless it is already there."""
    if target.exists() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                with open(partial, "wb") as file:
                    shutil.copyfileobj(response, file)
            partial.replace(target)
            return target
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2)


def read_boxes(csv_path, label_ids):
    """Read the huge CSV one line at a time, keeping only our animals."""
    boxes = defaultdict(list)
    groups = set()  # images with one box around a whole group of animals
    with open(csv_path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            class_id = label_ids.get(row["LabelName"])
            if class_id is None:
                continue
            if row["IsGroupOf"] == "1":
                groups.add(row["ImageID"])
                continue
            x1, x2 = float(row["XMin"]), float(row["XMax"])
            y1, y2 = float(row["YMin"]), float(row["YMax"])
            if x2 > x1 and y2 > y1:
                boxes[row["ImageID"]].append(
                    (class_id, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    for image_id in groups:
        boxes.pop(image_id, None)
    return boxes


def select(boxes, class_count, limit):
    """Pick up to `limit` images for each class."""
    by_class = defaultdict(set)
    for image_id, items in boxes.items():
        for item in items:
            by_class[item[0]].add(image_id)
    chosen = set()
    randomiser = random.Random(42)
    for class_id in range(class_count):
        ids = sorted(by_class[class_id])
        randomiser.shuffle(ids)
        chosen.update(ids[:limit])
    return sorted(chosen)


def download(classes, limits):
    class_file = fetch(CLASS_URL, CACHE / "train" / "metadata" / "classes.csv")
    with open(class_file, newline="", encoding="utf-8") as file:
        codes = {row[1]: row[0] for row in csv.reader(file) if len(row) >= 2}
    missing = set(classes) - set(codes)
    if missing:
        sys.exit(f"Not Open Images box classes: {sorted(missing)}. Edit config.yaml.")
    label_ids = {codes[name]: index for index, name in enumerate(classes)}

    for split, source_split in SPLITS.items():
        print(f"\n=== {split}: reading labels (can take a few minutes) ===", flush=True)
        csv_path = fetch(BOX_URLS[source_split],
                         CACHE / source_split / "labels" / "detections.csv")
        boxes = read_boxes(csv_path, label_ids)
        ids = select(boxes, len(classes), limits[split])
        clear_split(split)

        def save_one(image_id):
            try:
                source = fetch(
                    IMAGE_URL.format(split=source_split, image_id=image_id),
                    CACHE / source_split / "data" / f"{image_id}.jpg")
                shutil.copy2(source, DATASET / "images" / split / source.name)
            except OSError as error:
                print(f"Skipped {image_id}: {error}")
                return False
            lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
                     for c, x, y, w, h in boxes[image_id]]
            label = DATASET / "labels" / split / f"{image_id}.txt"
            label.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return True

        saved = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            for number, success in enumerate(pool.map(save_one, ids), 1):
                saved += success
                if number % 200 == 0 or number == len(ids):
                    print(f"{split}: {number}/{len(ids)} images", flush=True)
        if saved < len(ids) * 0.95:
            sys.exit("Too many downloads failed. Check the internet and run again.")


def verify(classes):
    """Check images, labels and classes. Also saves labelled preview images."""
    problems = []
    for split in SPLITS:
        images = {p.stem: p for p in (DATASET / "images" / split).iterdir()
                  if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
        labels = {p.stem: p for p in (DATASET / "labels" / split).glob("*.txt")}
        if not images:
            problems.append(f"{split}: no images")
        problems += [f"{split}: no label for {s}" for s in images.keys() - labels.keys()]
        problems += [f"{split}: no image for {s}" for s in labels.keys() - images.keys()]
        counts = Counter()
        for stem, label in labels.items():
            for number, line in enumerate(label.read_text().splitlines(), 1):
                try:
                    parts = line.split()
                    class_id = int(parts[0])
                    values = [float(v) for v in parts[1:]]
                    if (len(values) != 4 or not 0 <= class_id < len(classes)
                            or not all(0 <= v <= 1 for v in values)
                            or values[2] <= 0 or values[3] <= 0):
                        raise ValueError
                    counts[class_id] += 1
                except (ValueError, IndexError):
                    problems.append(f"{split}: bad line {number} in {label.name}")
        print(f"\n{split}: {len(images)} images, {sum(counts.values())} boxes")
        for class_id, name in enumerate(classes):
            print(f"  {name:<10} {counts[class_id]}")
            if not counts[class_id]:
                problems.append(f"{split}: class {name} has no boxes")

        common = sorted(images.keys() & labels.keys())
        for stem in random.sample(common, min(3, len(common))):
            image = read_image(images[stem])
            height, width = image.shape[:2]
            boxes = []
            for line in labels[stem].read_text().splitlines():
                c, cx, cy, w, h = map(float, line.split())
                boxes.append(Box(classes[int(c)], 1.0, (
                    int((cx - w / 2) * width), int((cy - h / 2) * height),
                    int((cx + w / 2) * width), int((cy + h / 2) * height))))
            preview = DATASET / "preview"
            preview.mkdir(exist_ok=True)
            save_image(preview / f"{split}_{stem}.jpg", draw_detections(image, boxes))

    if problems:
        print(f"\n{len(problems)} problem(s):")
        print("\n".join(problems[:20]))
        sys.exit(1)
    write_data_yaml()
    print("\nDataset is correctly prepared. Check the pictures in dataset/preview.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="only check the dataset")
    args = parser.parse_args()
    config = load_config()
    if not args.verify:
        download(config["classes"], config["dataset"]["max_per_class"])
    verify(config["classes"])


if __name__ == "__main__":
    main()
