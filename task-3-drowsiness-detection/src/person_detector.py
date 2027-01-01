from ultralytics import YOLO

from src.utils import ROOT


class PersonDetector:
    """Pretrained YOLOv8n (COCO). Downloads automatically on first use."""

    def __init__(self, config):
        self.model = YOLO(str(ROOT / config["yolo_weights"]))
        self.confidence = config["person_confidence"]

    def detect(self, frame):
        result = self.model(frame, classes=[0], conf=self.confidence, verbose=False)[0]
        return [tuple(map(int, box)) for box in result.boxes.xyxy.tolist()]
