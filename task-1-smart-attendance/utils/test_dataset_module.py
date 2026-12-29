"""
test_dataset_module.py
Tests the registry, quality checks and collector WITHOUT a webcam.
Uses a temporary folder, so your real dataset is never touched.

Run from the project root:
    python -m utils.test_dataset_module
"""

import copy
import tempfile
from pathlib import Path

import cv2
import numpy as np

from config.settings import load_settings
from core.dataset_collector import DatasetCollector, assess_face_quality
from core.face_detector import FaceDetector
from core.student_registry import StudentRegistry


def check(label: str, condition: bool) -> bool:
    print(f"[{'PASS' if condition else 'FAIL'}] {label}")
    return bool(condition)


def raises(function, *args, **kwargs) -> bool:
    try:
        function(*args, **kwargs)
    except ValueError:
        return True
    return False


class StubDetector:
    """Pretends to find faces, so the collector can be tested without a camera."""

    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, frame):
        return list(self.boxes)


def main() -> int:
    results = []
    rng = np.random.default_rng(0)

    with tempfile.TemporaryDirectory() as temp:
        temp_path = Path(temp)
        settings = copy.deepcopy(load_settings())
        settings["paths"]["student_dataset"] = str(temp_path / "students")
        settings["paths"]["student_list"] = str(temp_path / "students.csv")
        registry = StudentRegistry(settings)

        # ---- registry ----
        first = registry.add_student("Test Student One", consent_given=True)
        second = registry.add_student("Test Student Two", consent_given=True)
        results.append(check("IDs increase (Student_001, Student_002)",
                             (first["student_id"], second["student_id"])
                             == ("Student_001", "Student_002")))
        results.append(check("Student folders created",
                             registry.student_folder("Student_001").is_dir()))
        results.append(check("Duplicate name rejected (any case)",
                             raises(registry.add_student, "test student one", True)))
        results.append(check("Invalid names rejected",
                             all(raises(registry.add_student, bad, True)
                                 for bad in ("", "A", "R2D2!"))))
        results.append(check("Registration without consent rejected",
                             raises(registry.add_student, "No Consent", False)))
        registry.rollback_student("Student_002")
        results.append(check("Rollback removes row and empty folder",
                             len(registry.list_students()) == 1
                             and not registry.student_folder("Student_002").exists()))
        results.append(check("Next ID reuses the rolled-back number",
                             registry.next_student_id() == "Student_002"))

        # ---- detector and quality ----
        detector = FaceDetector.from_settings(settings)
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        results.append(check("No face found in a blank frame",
                             detector.detect(blank) == []))
        dark = np.zeros((200, 200), dtype=np.uint8)
        flat = np.full((200, 200), 128, dtype=np.uint8)
        noisy = rng.integers(0, 256, (200, 200), dtype=np.uint8)
        results.append(check("Dark image rejected", not assess_face_quality(dark)[0]))
        results.append(check("Blurry (flat) image rejected",
                             not assess_face_quality(flat)[0]))
        results.append(check("Sharp, well-lit image accepted",
                             assess_face_quality(noisy)[0]))

        # ---- collector with a stub detector ----
        frame = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
        folder = registry.student_folder("Student_001")
        collector = DatasetCollector(folder, StubDetector([(100, 100, 200, 200)]),
                                     target_images=10, image_size=200,
                                     save_interval=0)
        collector.process_frame(frame)
        collector.process_frame(frame)
        results.append(check("Pauses after finishing a pose stage",
                             collector.total_saved == 2
                             and collector.waiting_for_next_stage))
        collector.process_frame(frame)
        results.append(check("Nothing saved while waiting for SPACE",
                             collector.total_saved == 2))
        collector.next_stage()
        for _ in range(30):
            if collector.done:
                break
            collector.process_frame(frame)
            if collector.waiting_for_next_stage:
                collector.next_stage()
        files = sorted(folder.glob("*.jpg"))
        results.append(check("Collector saves exactly the target (10 images)",
                             collector.done and len(files) == 10))
        image = cv2.imdecode(np.fromfile(files[0], dtype=np.uint8),
                             cv2.IMREAD_GRAYSCALE)
        results.append(check("Saved image is 200x200 grayscale",
                             image is not None and image.shape == (200, 200)))

        two_faces = DatasetCollector(
            temp_path / "two_faces",
            StubDetector([(50, 50, 150, 150), (300, 100, 150, 150)]),
            target_images=5, save_interval=0)
        two_faces.process_frame(frame)
        results.append(check("Nothing saved when two faces are visible",
                             two_faces.total_saved == 0))

    print()
    if all(results):
        print("Phase 4 modules are working (live webcam test is next).")
        return 0
    print("Some checks failed. Fix the FAIL lines above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())