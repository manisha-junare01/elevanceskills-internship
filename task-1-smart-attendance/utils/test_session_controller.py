"""
test_session_controller.py
Tests the background engine with fake camera/models (no hardware needed).

Run from the project root:
    python -m utils.test_session_controller
"""

import tempfile
import time

import numpy as np

from core.attendance_manager import MARKED, AttendanceManager
from core.camera import CameraError
from core.emotion_detector import EmotionModelNotFoundError, EmotionResult
from core.face_recognizer import ModelNotFoundError, RecognitionResult
from core.session_controller import SessionController, SynchronizedManager
from utils.helpers import today_str
from utils.test_attendance_manager import make_environment

NAMES = ["Test Student One", "Test Student Two", "Test Student Three"]


def check(label: str, condition: bool) -> bool:
    print(f"[{'PASS' if condition else 'FAIL'}] {label}")
    return bool(condition)


# ---------------- fakes ----------------
class FakeCamera:
    instances = []

    def __init__(self, index=0):
        self.released = False
        self._frame = np.random.default_rng(0).integers(
            0, 256, (480, 640, 3), dtype=np.uint8)
        FakeCamera.instances.append(self)

    def open(self):
        pass

    def read(self):
        time.sleep(0.02)
        return self._frame.copy()

    def release(self):
        self.released = True


class BrokenCamera(FakeCamera):
    def open(self):
        raise CameraError("Could not open camera 0.")


class FlakyCamera(FakeCamera):
    """Works for a few frames, then the camera 'disconnects'."""

    def __init__(self, index=0):
        super().__init__(index)
        self.reads = 0

    def read(self):
        self.reads += 1
        if self.reads > 5:
            raise CameraError("Camera opened but returned no frame.")
        return super().read()


class FakeDetector:
    def detect(self, frame):
        return [(100, 100, 200, 200)]


class FakeRecognizer:
    image_size = 200

    def __init__(self, student_id):
        self.student_id = student_id

    def load(self):
        pass

    def recognize(self, face):
        return RecognitionResult(self.student_id, 20.0, "Student_001")


class MissingRecognizer:
    def __init__(self, settings):
        pass

    def load(self):
        raise ModelNotFoundError(
            "Face model files not found. Train the model first.")


class FakeEmotion:
    def load(self):
        pass

    def predict(self, face):
        return EmotionResult("happy", 0.9, {"happy": 0.9})


class MissingEmotion:
    def load(self):
        raise EmotionModelNotFoundError("Emotion model files not found.")


# ---------------- helpers ----------------
def build(temp, camera=FakeCamera, recognizer_id="Student_001",
          emotion_factory=lambda s: FakeEmotion(),
          recognizer_factory=None):
    settings, registry, store = make_environment(temp, NAMES)
    settings["attendance_window"] = {"start_time": "00:00", "end_time": "23:59"}
    manager = SynchronizedManager(AttendanceManager(settings, registry, store))
    manager.start_session()
    FakeCamera.instances.clear()
    controller = SessionController(
        settings, manager, registry,
        camera_factory=camera,
        detector_factory=lambda s: FakeDetector(),
        recognizer_factory=recognizer_factory or (lambda s: FakeRecognizer(recognizer_id)),
        emotion_factory=emotion_factory,
    )
    return manager, controller, store


def collect(controller, until_kind, timeout=8.0):
    """Gather events until one of kind `until_kind` has arrived."""
    events = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        events.extend(controller.poll_events())
        if any(e.kind == until_kind for e in events):
            break
        time.sleep(0.02)
    return events


def main() -> int:
    results = []
    opts = dict(ignore_cleanup_errors=True)

    # ---- normal run ----
    with tempfile.TemporaryDirectory(**opts) as temp:
        manager, controller, store = build(temp)
        controller.start()
        events = collect(controller, "result")
        kinds = [e.kind for e in events]
        marked = [e for e in events if e.kind == "result"]
        results.append(check("Worker reports 'ready' before marking", "ready" in kinds))
        results.append(check("Student_001 marked Present through the worker",
                             bool(marked) and marked[0].result.outcome == MARKED))
        time.sleep(0.5)
        frame = controller.latest_frame()
        results.append(check("Annotated frames arrive with the recognised name",
                             frame is not None and frame.image.shape == (480, 640, 3)
                             and frame.faces and frame.faces[0].name == "Test Student One"))
        rows = store.read(today_str())
        results.append(check("Exactly one row saved (no duplicates), emotion recorded",
                             len(rows) == 1 and rows[0]["Emotion"] == "happy"))
        summary = manager.get_summary()
        results.append(check("Locked manager works from the GUI side too",
                             summary["present"] == 1 and manager.session_active is True))
        controller.stop()
        stopped = collect(controller, "stopped")
        controller.join(3)
        results.append(check("Stop sends 'stopped', thread ends, camera released",
                             any(e.kind == "stopped" for e in stopped)
                             and not controller.is_running
                             and FakeCamera.instances[0].released))

    # ---- unknown face ----
    with tempfile.TemporaryDirectory(**opts) as temp:
        manager, controller, store = build(temp, recognizer_id=None)
        controller.start()
        collect(controller, "ready")
        time.sleep(0.6)
        frame = controller.latest_frame()
        controller.stop()
        collect(controller, "stopped")
        results.append(check("Unknown face: shown as Unknown and never marked",
                             frame is not None and frame.faces[0].name == "Unknown"
                             and not store.file_for(today_str()).exists()))

    # ---- face model missing ----
    with tempfile.TemporaryDirectory(**opts) as temp:
        manager, controller, store = build(temp, recognizer_factory=MissingRecognizer)
        controller.start()
        events = collect(controller, "stopped")
        errors = [e for e in events if e.kind == "error"]
        results.append(check("Missing face model: clear error, then 'stopped'",
                             errors and "train" in errors[0].message.lower()
                             and events[-1].kind == "stopped"))
        results.append(check("Missing face model: camera was never opened",
                             not FakeCamera.instances))

    # ---- camera cannot be opened ----
    with tempfile.TemporaryDirectory(**opts) as temp:
        manager, controller, store = build(temp, camera=BrokenCamera)
        controller.start()
        events = collect(controller, "stopped")
        errors = [e for e in events if e.kind == "error"]
        results.append(check("Camera cannot open: clear error, then 'stopped'",
                             errors and "Could not open camera" in errors[0].message
                             and events[-1].kind == "stopped"))

    # ---- camera disconnects while running ----
    with tempfile.TemporaryDirectory(**opts) as temp:
        manager, controller, store = build(temp, camera=FlakyCamera)
        controller.start()
        events = collect(controller, "stopped")
        results.append(check("Camera lost mid-run: error reported and camera released",
                             any(e.kind == "error" for e in events)
                             and FakeCamera.instances[0].released))

    # ---- emotion model missing ----
    with tempfile.TemporaryDirectory(**opts) as temp:
        manager, controller, store = build(temp,
                                           emotion_factory=lambda s: MissingEmotion())
        controller.start()
        events = collect(controller, "result")
        ready = [e for e in events if e.kind == "ready"]
        rows = store.read(today_str())
        controller.stop()
        collect(controller, "stopped")
        results.append(check("Missing emotion model: attendance still works, warning shown",
                             ready and "emotion detection is off" in ready[0].message.lower()
                             and len(rows) == 1 and rows[0]["Emotion"] == ""))

    print()
    if all(results):
        print("Session controller is working.")
        return 0
    print("Some checks failed. Fix the FAIL lines above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())