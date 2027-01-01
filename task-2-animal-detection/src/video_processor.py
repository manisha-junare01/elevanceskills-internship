import queue
import threading
import time

import cv2

from animal_classifier import count_animals
from image_processor import draw_detections
from utils import output_path


class VideoProcessor(threading.Thread):
    """Processes a video in the background. It never touches the GUI directly.

    Counts are per frame. There is no tracking, so they are NOT unique animals.
    """

    def __init__(self, load_detector, path):
        super().__init__(daemon=True)
        self.load_detector = load_detector
        self.path = path
        self.frames = queue.Queue(maxsize=1)  # only the newest frame is kept
        self.stop_event = threading.Event()
        self.frame_count = 0
        self.peak_total = 0
        self.peak_carnivores = 0
        self.saved_path = None
        self.error = None

    def stop(self):
        self.stop_event.set()

    def _publish(self, item):
        if self.frames.full():
            try:
                self.frames.get_nowait()
            except queue.Empty:
                pass
        self.frames.put(item)

    def run(self):
        capture = writer = None
        try:
            detector = self.load_detector()
            capture = cv2.VideoCapture(str(self.path))
            if not capture.isOpened():
                raise ValueError("Could not open this video file.")
            fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
            while not self.stop_event.is_set():
                started = time.perf_counter()
                success, frame = capture.read()
                if not success:
                    break
                detections = detector.detect(frame)
                processed = draw_detections(frame, detections)
                if writer is None:
                    self.saved_path = output_path("videos", self.path, ".mp4")
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(self.saved_path), cv2.VideoWriter_fourcc(*"mp4v"),
                        fps, (width, height))
                    if not writer.isOpened():
                        raise ValueError("Could not create the output video.")
                writer.write(processed)
                total, carnivores = count_animals(detections)
                self.frame_count += 1
                self.peak_total = max(self.peak_total, total)
                self.peak_carnivores = max(self.peak_carnivores, carnivores)
                self._publish((frame, processed, detections))
                # Do not play faster than the original video
                self.stop_event.wait(max(0, 1 / fps - (time.perf_counter() - started)))
            if self.frame_count == 0 and not self.stop_event.is_set():
                raise ValueError("No frames could be read from this video.")
        except Exception as error:  # reported to the user by the GUI
            self.error = error
        finally:
            if capture is not None:
                capture.release()
            if writer is not None:
                writer.release()
