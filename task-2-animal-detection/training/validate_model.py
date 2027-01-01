"""Measure precision, recall, mAP and the confusion matrix on a dataset split."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ultralytics import YOLO

from utils import PROJECT_ROOT, load_config, write_data_yaml


def evaluate(split):
    model_path = PROJECT_ROOT / "models" / "best.pt"
    if not model_path.exists():
        sys.exit("models/best.pt not found. Run: python training/train_model.py")
    settings = load_config()["training"]
    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(write_data_yaml()), split=split, imgsz=settings["image_size"],
        batch=settings["batch"], workers=settings["workers"], plots=True,
        project=str(PROJECT_ROOT / "outputs" / "results"), name=split)

    box = metrics.box
    rows = [("ALL", box.mp, box.mr, box.map50, box.map)]
    for position, class_id in enumerate(box.ap_class_index):
        rows.append((model.names[int(class_id)], *box.class_result(position)))

    report = Path(metrics.save_dir) / "metrics.csv"
    with open(report, "w", encoding="utf-8") as file:
        file.write("class,precision,recall,mAP50,mAP50-95\n")
        for name, *values in rows:
            file.write(name + "," + ",".join(f"{v:.4f}" for v in values) + "\n")
    print(report.read_text())
    print(f"Confusion matrix and curves saved in: {metrics.save_dir}")


if __name__ == "__main__":
    evaluate("val")
