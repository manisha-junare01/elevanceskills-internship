import threading

from ultralytics import YOLO

from animal_config import ANIMAL_CLASSES
from detector_types import Box
from utils import PROJECT_ROOT, load_config


class AnimalDetector:
    """Loads YOUR trained weights and runs detection on one frame at a time."""

    def __init__(self):
        settings = load_config()["detection"]
        model_path = PROJECT_ROOT / settings["model_path"]
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found:\n{model_path}\n\n"
                "Train it first:\npython training/train_model.py")
        self.model = YOLO(str(model_path))
        unexpected = set(self.model.names.values()) - set(ANIMAL_CLASSES)
        if unexpected:
            raise ValueError(
                "This model was not trained on the classes in config.yaml. "
                "Train your own model with training/train_model.py.")
        self.confidence = settings["confidence"]
        self.image_size = settings["image_size"]
        self._lock = threading.Lock()

    def detect(self, frame):
        with self._lock:
            result = self.model.predict(
                frame, conf=self.confidence, imgsz=self.image_size, verbose=False)[0]
        detections = []
        for box in result.boxes:
            detections.append(Box(
                name=result.names[int(box.cls[0])],
                confidence=float(box.conf[0]),
                box=tuple(int(v) for v in box.xyxy[0].tolist())))
        return detections
