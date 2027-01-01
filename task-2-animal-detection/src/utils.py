from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config():
    with open(PROJECT_ROOT / "config.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def write_data_yaml():
    """Create dataset/data.yaml with this computer's paths."""
    data = {
        "path": (PROJECT_ROOT / "dataset").as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": dict(enumerate(load_config()["classes"])),
    }
    target = PROJECT_ROOT / "dataset" / "data.yaml"
    with open(target, "w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False)
    return target


def read_image(path):
    """Like cv2.imread, but also works with non-English Windows paths."""
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def save_image(path, image):
    success, buffer = cv2.imencode(Path(path).suffix, image)
    if not success:
        raise ValueError(f"Could not save image: {path}")
    buffer.tofile(str(path))


def output_path(folder, source, suffix):
    directory = PROJECT_ROOT / "outputs" / folder
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return directory / f"{Path(source).stem}_{stamp}{suffix}"
