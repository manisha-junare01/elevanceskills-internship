import queue
import threading
import time

import cv2

from src.utils import ROOT


class VideoProcessor:
    """Runs in a background thread; the GUI reads results from self.queue."""

    def __init__(self, processor):
        self.processor = processor
        self.queue = queue.Queue(maxsize=2)
        self.stop_event = threading.Event()
        self.thread = None

    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, path):
        self.stop_event.clear()
        self.queue = queue.Queue(maxsize=2)
        self.thread = threading.Thread(target=self._run, args=(path,), daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()

    def _send(self, item):
        while not self.stop_event.is_set():
            try:
                self.queue.put(item, timeout=0.1)
                return
            except queue.Full:
                pass

    def _run(self, path):
        capture, writer, peak, error = cv2.VideoCapture(path), None, [], None
        try:
            if not capture.isOpened():
                raise ValueError("Cannot open this video.")
            fps = capture.get(cv2.CAP_PROP_FPS) or 25
            step = max(1, int(self.processor.config["video_frame_step"]))
            target = ROOT / "outputs" / "videos" / f"result_{int(time.time())}.mp4"
            target.parent.mkdir(parents=True, exist_ok=True)
            index = 0
            while not self.stop_event.is_set():
                ok, frame = capture.read()
                if not ok:
                    break
                if index % step == 0:
                    output, people = self.processor.process(frame)
                    if writer is None:
                        size = (frame.shape[1], frame.shape[0])
                        writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 fps / step, size)
                    writer.write(output)
                    asleep = sum(p["status"] == "SLEEPING" for p in people)
                    if not peak or asleep > sum(p["status"] == "SLEEPING" for p in peak):
                        peak = people
                    self._send(("frame", frame, output, people))
                index += 1
        except Exception as exc:
            error = str(exc)
        finally:
            capture.release()
            if writer is not None:
                writer.release()
        self._send(("done", peak, error))
