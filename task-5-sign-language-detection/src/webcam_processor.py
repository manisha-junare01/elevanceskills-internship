import queue
import threading

import cv2

from hand_detector import draw_hands, frame_features
from time_manager import is_allowed


def open_camera(index):
    camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        raise RuntimeError("Could not open the webcam. Close other apps using it.")
    return camera


class WebcamProcessor(threading.Thread):
    """mode 'letters': confirm a held hand shape.
    mode 'words': collect frames while hands are visible, then classify the movement."""

    def __init__(self, detector, predictor, mode):
        super().__init__(daemon=True)
        self.detector, self.predictor, self.mode = detector, predictor, mode
        self.settings = predictor.settings
        self.frames = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.error = None
        self.text, self.confidence, self.history = "Show your hand", 0.0, []
        self._sequence, self._missing = [], 0
        self._last, self._count = None, 0

    def _accept(self, label):
        if label and (self.mode == "words" or not self.history or self.history[-1] != label):
            self.history = (self.history + [label])[-10:]

    def _letters(self, hands, features):
        if not hands:
            self._last, self._count = None, 0
            self.text, self.confidence = "Show your hand", 0.0
            return
        label, self.confidence = self.predictor.letter(features)
        self._count = self._count + 1 if label == self._last else 1
        self._last = label
        if self._count >= self.settings["stable_frames"]:
            self.text = label or "Not recognised"
            self._accept(label)

    def _words(self, hands, features):
        if hands:
            self._sequence.append(features)
            self._missing = 0
            self.text, self.confidence = "Signing... lower hands when done", 0.0
        elif self._sequence:
            self._missing += 1
        finished = self._missing >= 6 or len(self._sequence) >= 90
        if finished:
            if len(self._sequence) >= 8:
                label, self.confidence = self.predictor.word(self._sequence)
                self.text = label or "Not recognised"
                self._accept(label)
            else:
                self.text = "Too short, try again"
            self._sequence, self._missing = [], 0

    def run(self):
        camera = None
        try:
            camera = open_camera(self.settings["camera_index"])
            while not self.stop_event.is_set() and is_allowed():
                success, frame = camera.read()
                if not success:
                    raise RuntimeError("The webcam stopped sending frames.")
                hands = self.detector.detect(frame)
                height, width = frame.shape[:2]
                features = frame_features(hands, width, height)
                handler = self._letters if self.mode == "letters" else self._words
                handler(hands, features)
                preview = cv2.flip(frame, 1)  # mirror view for the user
                output = cv2.flip(draw_hands(frame, hands), 1)
                cv2.putText(output, f"{self.text} {self.confidence:.0%}", (15, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                if self.frames.full():
                    try:
                        self.frames.get_nowait()
                    except queue.Empty:
                        pass
                self.frames.put((preview, output))
        except Exception as error:  # shown by the GUI
            self.error = error
        finally:
            if camera is not None:
                camera.release()
