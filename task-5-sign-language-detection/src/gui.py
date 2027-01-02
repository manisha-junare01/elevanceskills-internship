import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

import time_manager
from gesture_classifier import load_model
from hand_detector import HandDetector
from image_processor import process_image
from sign_predictor import SignPredictor
from utils import read_image
from webcam_processor import WebcamProcessor


class SignApp:
    def __init__(self, root):
        self.root = root
        self.detector = self.predictor = None
        self.image_path = self.camera = self.job = None
        root.title("AI-Based Sign Language Detection and Recognition System")
        root.geometry("1150x720")
        root.minsize(950, 620)
        root.protocol("WM_DELETE_WINDOW", self.exit_app)
        self._build()
        self._buttons()
        root.after(300, self._startup_check)
        self._clock()

    def _build(self):
        tk.Label(self.root, text="AI-Based Sign Language Detection and Recognition System",
                 bg="#1e2a5a", fg="white", font=("Segoe UI", 17, "bold"),
                 pady=12).pack(fill="x")
        bar = ttk.Frame(self.root, padding=8)
        bar.pack(fill="x")
        self.buttons = {}
        for key, text, command in [
                ("upload", "Upload Image", self.upload), ("detect", "Detect Sign", self.detect),
                ("start", "Start Webcam", self.start), ("stop", "Stop Webcam", self.stop),
                ("clear", "Clear / Reset", self.clear), ("exit", "Exit", self.exit_app)]:
            self.buttons[key] = ttk.Button(bar, text=text, command=command)
            self.buttons[key].pack(side="left", expand=True, fill="x", padx=3)
        modes = ttk.Frame(self.root)
        modes.pack()
        self.mode = tk.StringVar(value="letters")
        self.radios = [ttk.Radiobutton(modes, text=text, value=value, variable=self.mode)
                       for text, value in (("Webcam: Letters (hold still)", "letters"),
                                           ("Webcam: Words (movement)", "words"))]
        for radio in self.radios:
            radio.pack(side="left", padx=10)

        self.status = tk.StringVar(value="Ready")
        tk.Label(self.root, textvariable=self.status, bg="#1e2a5a", fg="white",
                 anchor="w", padx=10).pack(side="bottom", fill="x")
        info = ttk.Frame(self.root, padding=8)
        info.pack(side="bottom", fill="x")
        self.result = tk.StringVar(value="Predicted sign: -")
        self.confidence = tk.StringVar(value="Confidence: -")
        self.history = tk.StringVar(value="Recognised so far: -")
        for variable, size in ((self.result, 18), (self.confidence, 13), (self.history, 12)):
            ttk.Label(info, textvariable=variable, font=("Segoe UI", size, "bold")).pack()
        ttk.Label(info, text=self._supported(), wraplength=900, justify="center").pack(pady=4)

        area = ttk.Frame(self.root, padding=6)
        area.pack(fill="both", expand=True)
        self.previews = {}
        titles = (("original", "Original image"), ("webcam", "Webcam preview"),
                  ("processed", "Processed output"))
        for column, (key, title) in enumerate(titles):
            box = ttk.LabelFrame(area, text=title)
            box.grid(row=0, column=column, sticky="nsew", padx=4)
            area.columnconfigure(column, weight=1, uniform="p")
            label = tk.Label(box, bg="#20242c")
            label.place(relx=0, rely=0, relwidth=1, relheight=1)
            self.previews[key] = label
        area.rowconfigure(0, weight=1)

    def _supported(self):
        lines = []
        for task in ("letters", "words"):
            try:
                labels = ", ".join(load_model(task)[1])
            except Exception:
                labels = "not trained yet"
            lines.append(f"Supported {task}: {labels}")
        return "\n".join(lines)

    def _show(self, key, image):
        label = self.previews[key]
        picture = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        picture.thumbnail((max(label.winfo_width(), 100), max(label.winfo_height(), 100)))
        label.photo = ImageTk.PhotoImage(picture)
        label.configure(image=label.photo)

    def _buttons(self):
        idle = self.camera is None and self.job is None
        states = {"upload": idle, "detect": idle and self.image_path is not None,
                  "start": idle, "stop": self.camera is not None,
                  "clear": True, "exit": True}
        for key, enabled in states.items():
            self.buttons[key].state(["!disabled" if enabled else "disabled"])
        for radio in self.radios:
            radio.state(["!disabled" if idle else "disabled"])

    def _startup_check(self):
        if not time_manager.is_allowed():
            messagebox.showwarning("Outside permitted time", time_manager.message())

    def _clock(self):
        if self.camera is None and self.job is None:
            allowed = time_manager.is_allowed()
            self.status.set("Ready (within permitted time)" if allowed
                            else time_manager.message())
        self.root.after(1000, self._clock)

    def _permitted(self):
        if time_manager.is_allowed():
            return True
        messagebox.showwarning("Outside permitted time", time_manager.message())
        return False

    def _load(self):
        if self.detector is None:
            self.detector = HandDetector()
            self.predictor = SignPredictor()

    def upload(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if not path:
            return
        try:
            image = read_image(path)
        except Exception as error:
            messagebox.showerror("Image error", str(error))
            return
        self.clear()
        self.image_path = path
        self._show("original", image)
        self._buttons()

    def detect(self):
        if not self._permitted():
            return
        job, path = queue.Queue(), self.image_path

        def work():
            try:
                self._load()
                job.put((process_image(self.detector, self.predictor, path), None))
            except Exception as error:
                job.put((None, error))

        self.job = job
        self.status.set("Detecting... the first run is slower.")
        self._buttons()
        threading.Thread(target=work, daemon=True).start()
        self._poll_image(job)

    def _poll_image(self, job):
        if job is not self.job:
            return
        try:
            data, error = job.get_nowait()
        except queue.Empty:
            self.root.after(50, self._poll_image, job)
            return
        self.job = None
        self._buttons()
        if error:
            messagebox.showerror("Detection error", str(error))
            return
        processed, label, confidence, text = data
        self._show("processed", processed)
        self.result.set(f"Predicted sign: {label or '-'}")
        self.confidence.set(f"Confidence: {confidence:.1%}")
        if label is None:
            messagebox.showinfo("Result", text)

    def start(self):
        if not self._permitted():
            return
        try:
            self._load()
            load_model(self.mode.get())
        except Exception as error:
            messagebox.showerror("Cannot start", str(error))
            return
        self.camera = WebcamProcessor(self.detector, self.predictor, self.mode.get())
        self.camera.start()
        self.status.set("Webcam running")
        self._buttons()
        self._poll_camera(self.camera)

    def _poll_camera(self, camera):
        if camera is not self.camera:
            return
        try:
            preview, output = camera.frames.get_nowait()
            self._show("webcam", preview)
            self._show("processed", output)
            self.result.set(f"Predicted sign: {camera.text}")
            self.confidence.set(f"Confidence: {camera.confidence:.1%}")
            self.history.set("Recognised so far: " + (" | ".join(camera.history) or "-"))
        except queue.Empty:
            pass
        if camera.is_alive():
            self.root.after(30, self._poll_camera, camera)
            return
        self.camera = None
        self._buttons()
        if camera.error:
            messagebox.showerror("Webcam error", str(camera.error))
        elif not camera.stop_event.is_set():
            messagebox.showwarning("Time is over", time_manager.message())

    def stop(self):
        if self.camera:
            self.camera.stop_event.set()

    def clear(self):
        if self.camera:
            self.camera.stop_event.set()
            self.camera.join(timeout=3)
        self.camera = self.job = self.image_path = None
        for label in self.previews.values():
            label.configure(image="")
            label.photo = None
        self.result.set("Predicted sign: -")
        self.confidence.set("Confidence: -")
        self.history.set("Recognised so far: -")
        self._buttons()

    def exit_app(self):
        self.clear()
        self.root.destroy()
