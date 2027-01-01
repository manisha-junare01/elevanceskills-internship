"""Fine-tune YOLO26n on the animal dataset. Saves models/best.pt."""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ultralytics import YOLO

from utils import PROJECT_ROOT, load_config, write_data_yaml


def main():
    settings = load_config()["training"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=settings["epochs"])
    parser.add_argument("--batch", type=int, default=settings["batch"])
    parser.add_argument("--device", default=None, help="0 for NVIDIA GPU, or cpu")
    args = parser.parse_args()

    if not any((PROJECT_ROOT / "dataset" / "images" / "train").glob("*.jpg")):
        sys.exit("No training images. Run: python training/prepare_dataset.py")

    # Transfer learning: start from COCO-pretrained weights, then train on our classes
    model = YOLO(settings["pretrained_weights"])
    model.train(
        data=str(write_data_yaml()), epochs=args.epochs, batch=args.batch,
        imgsz=settings["image_size"], patience=settings["patience"],
        workers=settings["workers"], device=args.device, seed=42,
        project=str(PROJECT_ROOT / "outputs" / "results"), name="train")

    best = Path(model.trainer.best)
    target = PROJECT_ROOT / "models" / "best.pt"
    shutil.copy2(best, target)
    print(f"\nYour trained model: {target}")
    print(f"Training graphs: {best.parent.parent}")


if __name__ == "__main__":
    main()
