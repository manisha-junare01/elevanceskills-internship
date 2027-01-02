"""Copy downloaded datasets into dataset/raw with clean class names.

python training/prepare_dataset.py --letters "C:\\path\\letters" --words "C:\\path\\Greetings"
python training/prepare_dataset.py            only show what is there
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from utils import IMAGE_TYPES, ROOT, VIDEO_TYPES, load_config

RAW = ROOT / "dataset" / "raw"


def clean(name):
    """'48. Hello' -> 'hello'"""
    return re.sub(r"^\d+\.\s*", "", name).strip().lower()


def import_files(source, task, names, types):
    source = Path(source)
    if not source.is_dir():
        sys.exit(f"Folder not found: {source}")
    copied = 0
    for file in source.rglob("*"):
        label = names.get(clean(file.parent.name))
        if label and file.suffix.lower() in types:
            target = RAW / task / label
            target.mkdir(parents=True, exist_ok=True)
            # parent folders keep names unique when the dataset has sub-folders
            relative = "_".join(file.relative_to(source).parts)
            shutil.copy2(file, target / relative[-120:])
            copied += 1
    print(f"Copied {copied} {task} files")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--letters", help="folder with one sub-folder per letter")
    parser.add_argument("--words", help="folder with one sub-folder per word")
    args = parser.parse_args()
    if args.letters:
        names = {c.lower(): c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}
        # "I" is a letter here; the word "I" lives in the words folder
        import_files(args.letters, "letters", names, IMAGE_TYPES)
    if args.words:
        names = {w.lower(): w for w in load_config()["words"]}
        import_files(args.words, "words", names, VIDEO_TYPES)
    for task, types in (("letters", IMAGE_TYPES), ("words", VIDEO_TYPES | {".npy"})):
        print(f"\n{task}:")
        folders = sorted(p for p in (RAW / task).glob("*") if p.is_dir())
        for folder in folders:
            count = sum(f.suffix.lower() in types for f in folder.iterdir())
            note = "  <- add more (20 or more is better)" if count < 20 else ""
            print(f"  {folder.name:<12}{count}{note}")
        if not folders:
            print("  nothing yet")


if __name__ == "__main__":
    main()
