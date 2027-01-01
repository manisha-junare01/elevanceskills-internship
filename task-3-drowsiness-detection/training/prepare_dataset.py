"""Split MRL eye images by SUBJECT (70/15/15 of people) to avoid data leakage."""
import argparse
import random
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(ROOT / "dataset" / "raw"))
    args = parser.parse_args()
    files = list(Path(args.source).rglob("s*_*.png"))
    subjects = sorted({f.name.split("_")[0] for f in files})
    if len(subjects) < 3:
        raise SystemExit("MRL images not found. Extract the dataset into dataset/raw.")
    random.Random(42).shuffle(subjects)
    n = max(1, round(len(subjects) * 0.15))
    split_of = {s: "test" if i < n else "val" if i < 2 * n else "train"
                for i, s in enumerate(subjects)}
    output = ROOT / "dataset" / "drowsiness"
    for old in output.rglob("*.png"):
        old.unlink()
    counts = Counter()
    for file in files:
        parts = file.stem.split("_")
        label = "awake" if parts[4] == "1" else "sleeping"
        split = split_of[parts[0]]
        target = output / split / label
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target / file.name)
        counts[(split, label)] += 1
    for key, value in sorted(counts.items()):
        print(*key, value)


if __name__ == "__main__":
    main()
