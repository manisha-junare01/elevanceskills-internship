"""
check_project.py
Checklist to run before a demo or review. Checks the settings, students,
models, folders, today's attendance file and the camera.

Run from the project root (close the app first, it needs the camera):
    python -m utils.check_project
    python -m utils.check_project --no-camera
    python -m utils.check_project --skip-models    (faster: does not load TensorFlow)
"""

import argparse
import json
import os
import sys
from datetime import datetime

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from config.settings import ensure_directories, load_settings, resolve_path
from core.camera import Camera, CameraError
from core.csv_store import AttendanceStore
from core.emotion_detector import (
    EmotionDetector,
    EmotionModelLoadError,
    EmotionModelNotFoundError,
)
from core.face_recognizer import FaceRecognizer, ModelLoadError, ModelNotFoundError
from core.student_registry import StudentRegistry
from utils.helpers import parse_hhmm, today_str

MIN_IMAGES = 10      # training needs at least this many per student
GOOD_IMAGES = 40     # guidance only
LONG_WINDOW_MINUTES = 180

_results = []


def add(level: str, message: str) -> None:
    _results.append(level)
    print(f"[{level}] {message}")


def read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, ValueError):
        return None


def check_python() -> None:
    version = sys.version_info
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    add("PASS" if (version.major, version.minor) == (3, 11) else "FAIL",
        f"Python {version.major}.{version.minor}.{version.micro}")
    add("PASS" if in_venv else "WARN",
        "Virtual environment is active" if in_venv
        else "Virtual environment is NOT active (activate attendance_env)")


def check_settings(settings: dict) -> None:
    window = settings["attendance_window"]
    start, end = parse_hhmm(window["start_time"]), parse_hhmm(window["end_time"])
    minutes = (end.hour * 60 + end.minute) - (start.hour * 60 + start.minute)
    add("PASS", f"Settings are valid. Attendance window {window['start_time']} "
                f"to {window['end_time']}")
    if (window["start_time"], window["end_time"]) != ("09:30", "10:00"):
        level = "WARN"
        note = "This is not the task default 09:30 to 10:00."
        if minutes > LONG_WINDOW_MINUTES:
            note += " The window is very long: is this a leftover TEST setting?"
        add(level, note + " Change it in the Settings tab if needed.")
    add("PASS", f"Match threshold {settings['face_recognition']['confidence_threshold']}, "
                f"emotion detection {'on' if settings['emotion']['enabled'] else 'off'}, "
                f"camera {settings['camera_index']}")


def check_folders(settings: dict) -> None:
    ensure_directories(settings)
    attendance_dir = resolve_path(settings, "attendance_dir")
    probe = attendance_dir / ".write_test"
    try:
        probe.write_text("ok")
        probe.unlink()
        add("PASS", "attendance_records folder is writable")
    except OSError as error:
        add("FAIL", f"Cannot write to {attendance_dir}: {error}")


def check_students(settings: dict, registry: StudentRegistry) -> list:
    students = registry.list_students()
    if len(students) < 2:
        add("FAIL", f"{len(students)} student(s) registered: at least 2 are needed "
                    "for recognition (3 or more recommended)")
    elif len(students) < 3:
        add("WARN", f"Only {len(students)} students registered (3 or more recommended)")
    else:
        add("PASS", f"{len(students)} students registered")

    trainable = []
    for student in students:
        sid, name = student["student_id"], student["name"]
        count = registry.image_count(sid)
        if not registry.student_folder(sid).exists():
            add("FAIL", f"{sid} ({name}): image folder is missing")
        elif count < MIN_IMAGES:
            add("FAIL", f"{sid} ({name}): {count} images, at least {MIN_IMAGES} needed")
        elif count < GOOD_IMAGES:
            add("WARN", f"{sid} ({name}): {count} images (about {GOOD_IMAGES}+ is better)")
            trainable.append(sid)
        else:
            add("PASS", f"{sid} ({name}): {count} images")
            trainable.append(sid)
        if student.get("consent_given") != "yes":
            add("FAIL", f"{sid} ({name}): no consent recorded")

    known = {s["student_id"] for s in students}
    if registry.dataset_dir.exists():
        orphans = [p.name for p in registry.dataset_dir.iterdir()
                   if p.is_dir() and p.name not in known]
        if orphans:
            add("WARN", f"Image folders with no registered student: {orphans}")
    return trainable


def check_face_model(settings: dict, trainable: list) -> None:
    recognizer = FaceRecognizer(settings)
    try:
        recognizer.load()
    except (ModelNotFoundError, ModelLoadError) as error:
        add("FAIL", f"Face model: {error}")
        return
    add("PASS", f"Face model loads ({len(recognizer.student_ids)} students)")
    if set(recognizer.student_ids) != set(trainable):
        add("WARN", "RETRAIN NEEDED: the trained students "
                    f"{sorted(recognizer.student_ids)} differ from the registered "
                    f"students with enough images {sorted(trainable)}")
    report = read_json(resolve_path(settings, "reports_dir") / "face_model_report.json")
    if report:
        trained = report.get("students", {})
        changed = [sid for sid in trainable
                   if sid in trained and trained[sid] != _count(settings, sid)]
        if changed:
            add("WARN", f"RETRAIN RECOMMENDED: image counts changed for {changed}")
        add("PASS", "Face training report found (accuracy "
                    f"{report['random_split']['accuracy'] * 100:.1f}% random split, "
                    f"{report['sequential_split']['accuracy'] * 100:.1f}% stricter split, "
                    "small test set)")
    else:
        add("WARN", "No face training report found")


def _count(settings: dict, student_id: str) -> int:
    return StudentRegistry(settings).image_count(student_id)


def check_emotion_model(settings: dict, skip_models: bool) -> None:
    if not settings["emotion"]["enabled"]:
        add("PASS", "Emotion detection is switched off in Settings (nothing to check)")
        return
    model_path = resolve_path(settings, "emotion_model")
    if not model_path.exists():
        add("WARN", "Emotion model not trained: attendance works, the Emotion column "
                    "will be empty")
        return
    report = read_json(resolve_path(settings, "reports_dir") / "emotion_model_report.json")
    if report is None:
        add("WARN", "No emotion training report found")
    elif report.get("quick_mode"):
        add("FAIL", "The emotion model comes from a QUICK test run: train it fully "
                    "(python -m training.train_emotion_model)")
    else:
        add("PASS", f"Emotion model report: {report['test_accuracy'] * 100:.1f}% on "
                    f"{report['test_images']} FER-2013 test images")
    if skip_models:
        add("PASS", "Emotion model file exists (loading skipped)")
        return
    detector = EmotionDetector(settings)
    try:
        detector.load()
        add("PASS", f"Emotion model loads ({len(detector.classes)} classes)")
    except (EmotionModelNotFoundError, EmotionModelLoadError) as error:
        add("FAIL", f"Emotion model: {error}")


def check_attendance_files(settings: dict) -> None:
    store = AttendanceStore(settings)
    today = today_str()
    rows = store.read(today)
    if rows:
        add("WARN", f"Today's attendance file already has {len(rows)} row(s). "
                    f"If they are test records, delete {store.file_for(today).name} "
                    "before the real session.")
    else:
        add("PASS", "No attendance records for today yet")
    days = list(store.directory.glob("attendance_*.csv"))
    add("PASS", f"{len(days)} attendance file(s) in attendance_records")


def check_camera(settings: dict) -> None:
    index = settings["camera_index"]
    try:
        with Camera(index) as camera:
            frame = camera.read()
        height, width = frame.shape[:2]
        add("PASS", f"Camera {index} works ({width}x{height}) and was released")
    except CameraError as error:
        add("FAIL", f"Camera: {error} (close the app and other camera programs)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the project before a demo.")
    parser.add_argument("--no-camera", action="store_true")
    parser.add_argument("--skip-models", action="store_true",
                        help="do not load TensorFlow (faster)")
    args = parser.parse_args()

    print("=== Smart Attendance: project check ===\n")
    check_python()
    try:
        settings = load_settings()
    except ValueError as error:
        add("FAIL", f"settings.json: {error}")
        print("\nFix settings.json first.")
        return 1
    check_settings(settings)
    check_folders(settings)
    registry = StudentRegistry(settings)
    trainable = check_students(settings, registry)
    check_face_model(settings, trainable)
    check_emotion_model(settings, args.skip_models)
    check_attendance_files(settings)
    if not args.no_camera:
        check_camera(settings)

    fails, warns = _results.count("FAIL"), _results.count("WARN")
    print(f"\n{fails} problem(s), {warns} warning(s).")
    if fails:
        print("Fix every FAIL before the demo.")
        return 1
    if warns:
        print("Read each WARN: they are not errors, but they may matter.")
    else:
        print("Everything looks ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
