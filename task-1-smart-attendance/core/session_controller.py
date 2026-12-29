"""
session_controller.py
Runs the live attendance pipeline on a background thread so the GUI never
freezes:  camera -> face detection -> recognition -> emotion -> manager.

The GUI talks to it through two queues:
  * events: reliable messages (status, ready, result, error, stopped)
  * frames: only the LATEST annotated frame (older frames are dropped)

Event kinds:
  status   message                 progress text (loading models...)
  ready    message                 camera is running
  result   result (MarkResult)     MARKED, or STORAGE_ERROR (rate limited)
  error    message                 something failed, a "stopped" follows
  stopped                          the worker has finished (always sent)
  frame    image, faces            (from latest_frame(), not poll_events())
"""

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np

from core.attendance_manager import MARKED, STORAGE_ERROR, MarkResult
from core.camera import Camera, CameraError
from core.emotion_detector import (
    EmotionDetector,
    EmotionModelLoadError,
    EmotionModelNotFoundError,
)
from core.face_detector import FaceDetector, crop_face
from core.face_recognizer import (
    FaceRecognizer,
    ModelLoadError,
    ModelNotFoundError,
)

logger = logging.getLogger(__name__)

GREEN = (0, 255, 0)
RED = (0, 0, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


class SynchronizedManager:
    """
    Wraps an AttendanceManager so that every method call holds a lock.
    The GUI thread and the worker thread can then use it safely.
    """

    def __init__(self, manager) -> None:
        self._manager = manager
        self._lock = threading.RLock()

    def __getattr__(self, name):
        attribute = getattr(self._manager, name)
        if not callable(attribute):
            return attribute

        def locked_call(*args, **kwargs):
            with self._lock:
                return attribute(*args, **kwargs)

        return locked_call


@dataclass
class FaceInfo:
    box: tuple
    student_id: Optional[str]
    name: str                 # "Unknown" for unrecognised faces
    distance: float
    emotion: Optional[str]
    message: str              # what the attendance manager decided


@dataclass
class SessionEvent:
    kind: str
    message: str = ""
    image: Optional[np.ndarray] = None
    faces: List[FaceInfo] = field(default_factory=list)
    result: Optional[MarkResult] = None


def _draw_face(image, box, name, emotion, known) -> None:
    x, y, w, h = box
    color = GREEN if known else RED
    cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
    label = f"{name} | {emotion}" if emotion else name
    text_y = y - 8 if y > 25 else y + h + 22
    cv2.putText(image, label, (x, text_y), FONT, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, label, (x, text_y), FONT, 0.6, color, 1, cv2.LINE_AA)


class SessionController:
    MAX_FACES = 3                    # faces processed per frame
    STORAGE_ERROR_INTERVAL = 5.0     # seconds between repeated save errors

    def __init__(
        self,
        settings: dict,
        manager,
        registry,
        camera_factory=Camera,
        detector_factory=FaceDetector.from_settings,
        recognizer_factory=FaceRecognizer,
        emotion_factory=EmotionDetector,
        frame_delay: float = 0.005,
    ) -> None:
        self.settings = settings
        self.manager = manager
        self.registry = registry
        self._camera_factory = camera_factory
        self._detector_factory = detector_factory
        self._recognizer_factory = recognizer_factory
        self._emotion_factory = emotion_factory
        self._frame_delay = frame_delay

        self._events: "queue.Queue[SessionEvent]" = queue.Queue()
        self._frames: "queue.Queue[SessionEvent]" = queue.Queue(maxsize=1)
        self._stop_flag = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ---------- control (called from the GUI thread) ----------
    def start(self) -> None:
        if self.is_running:
            return
        self._stop_flag.clear()
        self._thread = threading.Thread(
            target=self._run, name="attendance-session", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Ask the worker to stop. It sends a 'stopped' event when done."""
        self._stop_flag.set()

    def join(self, timeout: Optional[float] = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def poll_events(self) -> List[SessionEvent]:
        events = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except queue.Empty:
                return events

    def latest_frame(self) -> Optional[SessionEvent]:
        try:
            return self._frames.get_nowait()
        except queue.Empty:
            return None

    # ---------- worker thread ----------
    def _emit(self, kind, message="", result=None) -> None:
        self._events.put(SessionEvent(kind, message=message, result=result))

    def _push_frame(self, event: SessionEvent) -> None:
        """Keep only the newest frame."""
        try:
            self._frames.put_nowait(event)
        except queue.Full:
            try:
                self._frames.get_nowait()
            except queue.Empty:
                pass
            try:
                self._frames.put_nowait(event)
            except queue.Full:
                pass

    def _load_emotion(self):
        if not self.settings["emotion"]["enabled"]:
            return None
        self._emit("status",
                   "Loading emotion model (the first load can take a few seconds)...")
        try:
            detector = self._emotion_factory(self.settings)
            detector.load()
            return detector
        except (EmotionModelNotFoundError, EmotionModelLoadError) as error:
            logger.warning("Emotion detection disabled: %s", error)
            return None

    def _run(self) -> None:
        camera = None
        try:
            self._emit("status", "Loading the face model...")
            recognizer = self._recognizer_factory(self.settings)
            recognizer.load()
            emotion = self._load_emotion()
            detector = self._detector_factory(self.settings)
            names = {s["student_id"]: s["name"]
                     for s in self.registry.list_students()}

            self._emit("status", "Opening the camera...")
            camera = self._camera_factory(self.settings["camera_index"])
            camera.open()

            if emotion is not None:
                ready = "Attendance is running. Emotion detection is on."
            elif self.settings["emotion"]["enabled"]:
                ready = ("Attendance is running. Emotion detection is off "
                         "(emotion model not available).")
            else:
                ready = "Attendance is running. Emotion detection is off (disabled in settings)."
            self._emit("ready", ready)
            self._loop(camera, detector, recognizer, emotion, names)
        except (ModelNotFoundError, ModelLoadError) as error:
            self._emit("error", str(error))
        except CameraError as error:
            self._emit("error", str(error))
        except Exception as error:  # noqa: BLE001 - never let the thread die silently
            logger.exception("Attendance session crashed")
            self._emit("error", f"Unexpected error: {error}. See logs/app.log.")
        finally:
            if camera is not None:
                try:
                    camera.release()
                except Exception:  # noqa: BLE001
                    logger.exception("Could not release the camera")
            self._emit("stopped")

    def _loop(self, camera, detector, recognizer, emotion, names) -> None:
        last_storage_report = 0.0
        while not self._stop_flag.is_set():
            frame = camera.read()
            annotated, faces, results = self._process_frame(
                frame, detector, recognizer, emotion, names)
            for result in results:
                if result.outcome == MARKED:
                    self._emit("result", result.message, result)
                elif result.outcome == STORAGE_ERROR:
                    now = time.monotonic()
                    if now - last_storage_report >= self.STORAGE_ERROR_INTERVAL:
                        last_storage_report = now
                        self._emit("result", result.message, result)
            self._push_frame(SessionEvent("frame", image=annotated, faces=faces))
            time.sleep(self._frame_delay)

    def _process_frame(self, frame, detector, recognizer, emotion, names):
        annotated = frame.copy()
        faces: List[FaceInfo] = []
        results: List[MarkResult] = []
        for box in detector.detect(frame)[: self.MAX_FACES]:
            face = crop_face(frame, box, recognizer.image_size)
            recognition = recognizer.recognize(face)

            emotion_label = None
            if emotion is not None:
                try:
                    emotion_label = emotion.predict(face).label
                except Exception:  # noqa: BLE001
                    logger.exception("Emotion prediction failed")

            result = self.manager.process_recognition(
                recognition.student_id, emotion_label)
            known = recognition.student_id is not None
            name = (names.get(recognition.student_id, recognition.student_id)
                    if known else "Unknown")
            _draw_face(annotated, box, name, emotion_label, known)
            faces.append(FaceInfo(box, recognition.student_id, name,
                                  recognition.distance, emotion_label,
                                  result.message))
            results.append(result)
        return annotated, faces, results