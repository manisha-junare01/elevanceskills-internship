"""
register_student_cli.py
Terminal tool to register a student and capture face images.

Run from the project root:
    python -m utils.register_student_cli                    (new student)
    python -m utils.register_student_cli --list             (show students)
    python -m utils.register_student_cli --add Student_001  (more images)
"""

import argparse
import logging

import cv2

from config.settings import ensure_directories, load_settings
from core.camera import Camera, CameraError
from core.dataset_collector import DatasetCollector
from core.face_detector import FaceDetector
from core.student_registry import StudentRegistry
from utils.logger import setup_logging

logger = logging.getLogger(__name__)
WINDOW_NAME = "Register Student"


def run_capture(settings, registry, student_id, target_images) -> int:
    """Open the camera and collect images. Returns how many were saved."""
    detector = FaceDetector.from_settings(settings)
    collector = DatasetCollector(
        folder=registry.student_folder(student_id),
        detector=detector,
        target_images=target_images,
        image_size=settings["face_recognition"]["image_size"],
    )
    camera = Camera(settings["camera_index"])
    try:
        camera.open()
        print("Camera ready. Follow the on-screen instructions. "
              "Press SPACE between poses, Q to quit.")
        while not collector.done:
            frame = camera.read()
            annotated, _ = collector.process_frame(frame)
            cv2.imshow(WINDOW_NAME, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key == ord(" ") and collector.waiting_for_next_stage:
                collector.next_stage()
            # Stop if the user closes the window with the X button
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return collector.total_saved


def list_students(registry) -> None:
    students = registry.list_students()
    if not students:
        print("No students registered yet.")
        return
    print(f"{'ID':<14}{'Name':<30}{'Images':>7}  Registered")
    for student in students:
        count = registry.image_count(student["student_id"])
        print(f"{student['student_id']:<14}{student['name']:<30}"
              f"{count:>7}  {student['registered_on']}")


def register_new(settings, registry, count) -> int:
    name = input("Student full name: ")
    print("\nFace images will be stored ONLY on this computer and used only "
          "for attendance.")
    answer = input("Has this person agreed to this? (yes/no): ").strip().lower()
    student = registry.add_student(name, consent_given=(answer == "yes"))
    student_id = student["student_id"]
    print(f"\nRegistered {student['name']} as {student_id}.")

    try:
        saved = run_capture(settings, registry, student_id, count)
    except Exception:
        # Do not leave an empty registration behind after a camera failure
        if registry.image_count(student_id) == 0:
            registry.rollback_student(student_id)
        raise

    if saved == 0:
        registry.rollback_student(student_id)
        print("No images were captured, so the registration was cancelled.")
        return 1

    print(f"\nSaved {saved} images to {registry.student_folder(student_id)}")
    if saved < count:
        print(f"Only {saved} of {count} images were collected. Add more with:\n"
              f"  python -m utils.register_student_cli --add {student_id}")
    return 0


def add_images(settings, registry, student_id, count) -> int:
    student = registry.get_student(student_id)  # raises KeyError if unknown
    print(f"Adding images for {student['name']} ({student_id}). "
          f"Currently {registry.image_count(student_id)} images.")
    saved = run_capture(settings, registry, student_id, count)
    print(f"Saved {saved} more images. "
          f"Total now: {registry.image_count(student_id)}.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Register students.")
    parser.add_argument("--list", action="store_true", help="list students")
    parser.add_argument("--add", metavar="STUDENT_ID",
                        help="capture more images for an existing student")
    parser.add_argument("--count", type=int,
                        help="images to capture (default from settings)")
    args = parser.parse_args()

    setup_logging()
    settings = load_settings()
    ensure_directories(settings)
    registry = StudentRegistry(settings)
    count = args.count or settings["face_recognition"]["images_per_student"]

    try:
        if args.list:
            list_students(registry)
            return 0
        if args.add:
            return add_images(settings, registry, args.add, count)
        return register_new(settings, registry, count)
    except (ValueError, KeyError, CameraError) as error:
        print(f"\nERROR: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())