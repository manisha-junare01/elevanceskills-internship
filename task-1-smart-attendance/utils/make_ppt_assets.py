"""
make_ppt_assets.py
Creates three pictures for the presentation in docs/ppt_assets/:
  dataset_grid.png     a grid of saved face images of ONE student
  lbp_demo.png         how LBPH turns a face into a texture-code picture
  emotion_samples.png  sample images of the 7 FER-2013 emotion classes

Run from the project root:
    python -m utils.make_ppt_assets
    python -m utils.make_ppt_assets --student Student_001
Use only your OWN face (or a person who agreed) in a presentation.
"""

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from config.settings import PROJECT_ROOT, load_settings, resolve_path  # noqa: E402
from core.student_registry import StudentRegistry  # noqa: E402

OUTPUT_DIR = PROJECT_ROOT / "docs" / "ppt_assets"


def read_gray(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8),
                         cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read {path}")
    return image


def write_png(path: Path, image: np.ndarray) -> None:
    success, buffer = cv2.imencode(".png", image)
    if not success:
        raise IOError("Could not encode the picture.")
    path.write_bytes(buffer.tobytes())


def lbp_image(gray: np.ndarray) -> np.ndarray:
    """LBP code (0-255) for every inner pixel: 8 neighbours, radius 1."""
    g = gray.astype(np.int16)
    centre = g[1:-1, 1:-1]
    code = np.zeros(centre.shape, dtype=np.uint8)
    neighbours = [(-1, -1), (-1, 0), (-1, 1), (0, 1),
                  (1, 1), (1, 0), (1, -1), (0, -1)]
    for bit, (dy, dx) in enumerate(neighbours):
        shifted = g[1 + dy: g.shape[0] - 1 + dy, 1 + dx: g.shape[1] - 1 + dx]
        code |= ((shifted >= centre).astype(np.uint8) << bit)
    return code


def student_files(registry: StudentRegistry, student_id: str):
    files = sorted(registry.student_folder(student_id).glob("*.jpg"))
    if len(files) < 20:
        raise SystemExit(f"{student_id} has only {len(files)} images (need 20+).")
    return files


def make_dataset_grid(files) -> Path:
    chosen = files[:: max(1, len(files) // 20)][:20]
    tiles = [cv2.resize(read_gray(p), (120, 120)) for p in chosen]
    rows = [np.hstack(tiles[i * 5:(i + 1) * 5]) for i in range(4)]
    path = OUTPUT_DIR / "dataset_grid.png"
    write_png(path, np.vstack(rows))
    return path


def make_lbp_demo(files) -> Path:
    gray = cv2.resize(read_gray(files[len(files) // 2]), (200, 200))
    codes = lbp_image(gray)
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("1. Grayscale face")
    axes[1].imshow(codes, cmap="gray")
    axes[1].set_title("2. LBP code of every pixel")
    axes[2].imshow(gray, cmap="gray")
    for line in range(0, 201, 25):
        axes[2].axhline(line, color="#00E5FF", linewidth=0.8)
        axes[2].axvline(line, color="#00E5FF", linewidth=0.8)
    axes[2].set_title("3. 8x8 grid: one histogram per cell")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    path = OUTPUT_DIR / "lbp_demo.png"
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)
    return path


def make_emotion_samples(settings: dict) -> Path:
    root = resolve_path(settings, "emotion_dataset") / "test"
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    columns = 6
    figure, axes = plt.subplots(len(classes), columns,
                                figsize=(columns * 1.3, len(classes) * 1.3))
    for row, name in enumerate(classes):
        files = sorted((root / name).glob("*"))[::50][:columns]
        for column in range(columns):
            axis = axes[row][column]
            axis.axis("off")
            if column < len(files):
                axis.imshow(read_gray(files[column]), cmap="gray")
        axes[row][0].text(-0.15, 0.5, name, transform=axes[row][0].transAxes,
                          ha="right", va="center", fontsize=11, fontweight="bold")
    figure.subplots_adjust(left=0.18, right=0.99, top=0.99, bottom=0.01,
                           wspace=0.05, hspace=0.05)
    path = OUTPUT_DIR / "emotion_samples.png"
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Create pictures for the PPT.")
    parser.add_argument("--student", default="Student_001",
                        help="whose face images to use (default Student_001)")
    args = parser.parse_args()

    settings = load_settings()
    registry = StudentRegistry(settings)
    try:
        registry.get_student(args.student)
    except KeyError as error:
        print(f"ERROR: {error}")
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    files = student_files(registry, args.student)
    created = [make_dataset_grid(files), make_lbp_demo(files)]
    try:
        created.append(make_emotion_samples(settings))
    except (OSError, ValueError) as error:
        print(f"WARNING: emotion samples skipped: {error}")
    for path in created:
        print(f"Created {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())