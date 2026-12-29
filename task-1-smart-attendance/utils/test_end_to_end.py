"""
test_end_to_end.py
Runs your REAL trained models on your REAL saved face images through the
real background engine, attendance manager, CSV storage, verification and
Excel export. Attendance is written to a temporary folder, never to your
real attendance_records. The camera is replaced by saved images, and face
detection by a full-frame box, because the saved images are already face
crops (live detection is tested with the real webcam in the rehearsal).

Run from the project root (takes up to a minute: it loads TensorFlow):
    python -m utils.test_end_to_end
"""

import copy
import json
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np

from config.settings import load_settings
from core.attendance_manager import MARKED, AttendanceManager
from core.attendance_reports import AttendanceReports
from core.csv_store import AttendanceStore
from core.face_recognizer import FaceRecognizer, ModelLoadError, ModelNotFoundError
from core.session_controller import SessionController, SynchronizedManager
from core.student_registry import StudentRegistry
from utils.helpers import today_str

TIMEOUT_SECONDS = 120
IMAGES_PER_STUDENT = 24
BLOCK = 15


def check(label: str, condition: bool) -> bool:
    print(f"[{'PASS' if condition else 'FAIL'}] {label}")
    return bool(condition)


class PlaybackCamera:
    """Plays saved face images as if they came from a webcam."""
    instances = []

    def __init__(self, frames):
        self._frames = frames
        self._index = 0
        self.released = False
        PlaybackCamera.instances.append(self)

    def open(self):
        pass

    def read(self):
        time.sleep(0.02)
        frame = self._frames[self._index % len(self._frames)]
        self._index += 1
        return frame.copy()

    def release(self):
        self.released = True


class FullFrameDetector:
    def detect(self, frame):
        height, width = frame.shape[:2]
        return [(0, 0, width, height)]


def load_images(registry, student_id, size):
    folder = registry.student_folder(student_id)
    files = sorted(folder.glob("*.jpg"))
    files = files[::max(1, len(files) // IMAGES_PER_STUDENT)][:IMAGES_PER_STUDENT]
    images = []
    for path in files:
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8),
                             cv2.IMREAD_GRAYSCALE)
        if image is not None:
            images.append(cv2.resize(image, (size, size)))
    return images


def main() -> int:
    settings = copy.deepcopy(load_settings())
    registry = StudentRegistry(settings)
    names = {s["student_id"]: s["name"] for s in registry.list_students()}

    probe = FaceRecognizer(settings)
    try:
        probe.load()
    except (ModelNotFoundError, ModelLoadError) as error:
        print(f"[SKIP] {error}")
        return 0
    ids = [sid for sid in probe.student_ids if sid in names
           and registry.image_count(sid) >= BLOCK]
    if len(ids) < 2:
        print("[SKIP] Need at least 2 trained students with saved images.")
        return 0

    results = []
    size = probe.image_size

    # ---- recognition on the saved images (information + sanity check) ----
    images = {sid: load_images(registry, sid, size) for sid in ids}
    print(f"Threshold in settings: {probe.threshold}\n")
    for sid in ids:
        accepted = sum(1 for img in images[sid]
                       if probe.recognize(img).student_id == sid)
        total = len(images[sid])
        print(f"  {sid} ({names[sid]}): {accepted}/{total} own images accepted "
              "(these are TRAINING images, so this is optimistic)")
        results.append(check(f"{sid}: at least half of the own images are accepted",
                             accepted * 2 >= total))

    noise = np.random.default_rng(0).integers(0, 256, (size, size), dtype=np.uint8)
    noise_result = probe.recognize(noise)
    print(f"  Random noise image: nearest {noise_result.nearest_id}, "
          f"distance {noise_result.distance:.0f}")
    results.append(check("A random-noise image is NOT accepted as a student",
                         noise_result.student_id is None))

    # ---- full pipeline with the real models ----
    frames = []
    for sid in ids:
        for image in images[sid][:BLOCK]:
            frames.append(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        settings["paths"]["attendance_dir"] = str(Path(temp) / "attendance")
        settings["attendance_window"] = {"start_time": "00:00", "end_time": "23:59"}
        store = AttendanceStore(settings)
        manager = SynchronizedManager(AttendanceManager(settings, registry, store))
        manager.start_session()
        PlaybackCamera.instances.clear()
        controller = SessionController(
            settings, manager, registry,
            camera_factory=lambda index: PlaybackCamera(frames),
            detector_factory=lambda s: FullFrameDetector())

        print("\nLoading the real models and playing saved images "
              f"(up to {TIMEOUT_SECONDS} s)...")
        controller.start()
        ready, errors, marked = None, [], {}
        deadline = time.monotonic() + TIMEOUT_SECONDS
        while time.monotonic() < deadline and len(marked) < len(ids) and not errors:
            for event in controller.poll_events():
                if event.kind == "ready":
                    ready = event.message
                elif event.kind == "error":
                    errors.append(event.message)
                elif (event.kind == "result"
                      and event.result.outcome == MARKED):
                    marked[event.result.student_id] = event.result
            time.sleep(0.05)

        results.append(check("Engine started with the real models", ready is not None
                             and not errors))
        if errors:
            print(f"       error: {errors[0]}")
        results.append(check("Every trained student was marked Present",
                             set(marked) == set(ids)))

        time.sleep(2.0)    # more frames: duplicates must not appear
        today = today_str()
        rows = store.read(today)
        results.append(check("One row per student (no duplicates)",
                             sorted(r["Student_ID"] for r in rows) == sorted(ids)))
        results.append(check("Rows have the correct names and status Present",
                             all(r["Status"] == "Present"
                                 and r["Name"] == names[r["Student_ID"]]
                                 and r["Date"] == today
                                 and len(r["Time"]) == 8 for r in rows)))

        if ready and "emotion detection is on" in ready.lower():
            class_file = Path(settings["paths"]["emotion_model"]).name
            classes = json.loads(
                (Path(__file__).resolve().parent.parent / "models"
                 / "emotion_classes.json").read_text(encoding="utf-8"))
            results.append(check("Emotion column holds valid emotion names",
                                 all(r["Emotion"] in classes for r in rows)))
            print("       emotions: " + ", ".join(f"{r['Name']}={r['Emotion']}" for r in rows))
        else:
            print("[INFO] Emotion detection was off, so the emotion check is skipped.")

        reports = AttendanceReports(settings, store, registry)
        results.append(check("Verification finds no problems in the CSV",
                             reports.verify_day(today) == []))
        results.append(check("Excel export works",
                             reports.export_excel(today).exists()))

        controller.stop()
        deadline = time.monotonic() + 10
        stopped = False
        while time.monotonic() < deadline and not stopped:
            stopped = any(e.kind == "stopped" for e in controller.poll_events())
            time.sleep(0.05)
        controller.join(3)
        results.append(check("Stop ends the thread and releases the camera",
                             stopped and not controller.is_running
                             and PlaybackCamera.instances[0].released))

    print()
    if all(results):
        print("End-to-end test passed.")
        return 0
    print("Some checks failed. Read the FAIL lines above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())