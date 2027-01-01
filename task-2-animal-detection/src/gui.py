import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from animal_classifier import count_animals, is_carnivore
from detector import AnimalDetector
from image_processor import process_image
from utils import read_image
from video_processor import VideoProcessor

BG, HEADER, PANEL, TEXT = "#eef1ec", "#1f3d2f", "#ffffff", "#1d2420"


class Preview(tk.Frame):
    """A resizable box that shows one OpenCV frame, keeping its shape."""

    def __init__(self, parent, title):
        super().__init__(parent, bg=PANEL)
        tk.Label(self, text=title, bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=10, pady=6)
        self.area = tk.Frame(self, bg="#222825")
        self.area.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.label = tk.Label(self.area, bg="#222825", fg="#c9d1cc")
        self.label.place(relwidth=1, relheight=1)
        self.frame = None
        self.area.bind("<Configure>", lambda event: self.render())
        self.clear()

    def show(self, frame):
        self.frame = frame
        self.render()

    def clear(self):
        self.frame = None
        self.label.configure(image="", text="Nothing to show yet")
        self.label.image = None

    def render(self):
        if self.frame is None:
            return
        picture = Image.fromarray(cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB))
        picture.thumbnail((max(self.area.winfo_width(), 50),
                           max(self.area.winfo_height(), 50)))
        photo = ImageTk.PhotoImage(picture)
        self.label.configure(image=photo, text="")
        self.label.image = photo  # keep a reference so it is not deleted


class AnimalApp:
    def __init__(self, root):
        self.root = root
        self.detector = None
        self.detector_lock = threading.Lock()
        self.image_path = self.video_path = None
        self.video_job = None
        self.image_job = None  # queue of the running image detection

        root.title("Animal Detection and Classification System")
        root.geometry("1180x740")
        root.minsize(960, 620)
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self.exit_app)
        self._build()
        self._set_buttons()

    def _build(self):
        header = tk.Frame(self.root, bg=HEADER)
        header.pack(fill="x")
        tk.Label(header, text="Animal Detection and Classification System",
                 bg=HEADER, fg="white", font=("Segoe UI", 20, "bold")).pack(pady=(10, 0))
        tk.Label(header, text="Red boxes are carnivores. Green boxes are other animals.",
                 bg=HEADER, fg="#cfe0d6", font=("Segoe UI", 10)).pack(pady=(0, 10))

        bar = tk.Frame(self.root, bg=BG)
        bar.pack(fill="x", padx=12, pady=10)
        actions = [
            ("upload_image", "Upload Image", self.upload_image),
            ("upload_video", "Upload Video", self.upload_video),
            ("detect", "Detect Animals", self.detect_image),
            ("start", "Start Video Detection", self.start_video),
            ("stop", "Stop Video Detection", self.stop_video),
            ("clear", "Clear / Reset", self.clear),
            ("exit", "Exit", self.exit_app),
        ]
        self.buttons = {}
        for column, (key, text, command) in enumerate(actions):
            button = ttk.Button(bar, text=text, command=command)
            button.grid(row=0, column=column, sticky="ew", padx=3, ipady=4)
            bar.columnconfigure(column, weight=1)
            self.buttons[key] = button

        # Pack the bottom widgets first so they stay visible in small windows
        self.status = tk.StringVar(value="Upload an image or a video to begin.")
        tk.Label(self.root, textvariable=self.status, anchor="w", bg=HEADER,
                 fg="white", padx=10, pady=4).pack(side="bottom", fill="x")

        results = tk.Frame(self.root, bg=PANEL)
        results.pack(side="bottom", fill="x", padx=12, pady=10)
        counts = tk.Frame(results, bg=PANEL)
        counts.pack(side="left", padx=20, pady=8)
        self.total_var = tk.StringVar(value="Total animals: 0")
        self.carnivore_var = tk.StringVar(value="Carnivorous animals: 0")
        for variable, colour in ((self.total_var, TEXT), (self.carnivore_var, "#c0261d")):
            tk.Label(counts, textvariable=variable, bg=PANEL, fg=colour,
                     font=("Segoe UI", 15, "bold")).pack(anchor="w", pady=4)

        columns = ("name", "confidence", "type")
        self.table = ttk.Treeview(results, columns=columns, show="headings", height=6)
        for column, title in zip(columns, ("Animal", "Confidence", "Type")):
            self.table.heading(column, text=title)
            self.table.column(column, width=130)
        scroll = ttk.Scrollbar(results, command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.table.pack(side="right", fill="both", expand=True, padx=(10, 0), pady=8)

        previews = tk.Frame(self.root, bg=BG)
        previews.pack(fill="both", expand=True, padx=12)
        self.original = Preview(previews, "Original")
        self.processed = Preview(previews, "Detection result")
        for column, preview in enumerate((self.original, self.processed)):
            preview.grid(row=0, column=column, sticky="nsew", padx=4)
            previews.columnconfigure(column, weight=1, uniform="preview")
        previews.rowconfigure(0, weight=1)

    # ---------- helpers ----------
    def _get_detector(self):
        """Load the model once. Called from background threads."""
        with self.detector_lock:
            if self.detector is None:
                self.detector = AnimalDetector()
            return self.detector

    def _set_buttons(self):
        video, image = self.video_job is not None, self.image_job is not None
        idle = not video and not image
        states = {
            "upload_image": idle, "upload_video": idle,
            "detect": idle and self.image_path is not None,
            "start": idle and self.video_path is not None,
            "stop": video, "clear": True, "exit": True,
        }
        for key, enabled in states.items():
            self.buttons[key].state(["!disabled" if enabled else "disabled"])

    def _show_results(self, detections):
        total, carnivores = count_animals(detections)
        self.total_var.set(f"Total animals: {total}")
        self.carnivore_var.set(f"Carnivorous animals: {carnivores}")
        self.table.delete(*self.table.get_children())
        for item in detections:
            kind = "Carnivore" if is_carnivore(item.name) else "Other"
            self.table.insert("", "end",
                              values=(item.name, f"{item.confidence:.1%}", kind))

    def _reset_views(self):
        self.original.clear()
        self.processed.clear()
        self._show_results([])

    # ---------- image ----------
    def upload_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if not path:
            return
        try:
            image = read_image(path)
        except Exception as error:
            messagebox.showerror("Image error", str(error))
            return
        self._reset_views()
        self.image_path, self.video_path = path, None
        self.original.show(image)
        self.status.set("Image loaded. Click Detect Animals.")
        self._set_buttons()

    def detect_image(self):
        job = queue.Queue()
        path = self.image_path

        def work():
            try:
                job.put((process_image(self._get_detector(), path), None))
            except Exception as error:
                job.put((None, error))

        self.image_job = job
        self.status.set("Detecting animals. The first run also loads the model...")
        self._set_buttons()
        threading.Thread(target=work, daemon=True).start()
        self._poll_image(job)

    def _poll_image(self, job):
        if job is not self.image_job:  # cleared by the user
            return
        try:
            result, error = job.get_nowait()
        except queue.Empty:
            self.root.after(50, self._poll_image, job)
            return
        self.image_job = None
        self._set_buttons()
        if error:
            self.status.set("Detection failed.")
            messagebox.showerror("Detection error", str(error))
            return
        processed, detections, saved = result
        self.processed.show(processed)
        self._show_results(detections)
        self.status.set(f"Done. Saved to {saved}")
        total, carnivores = count_animals(detections)
        messagebox.showinfo(
            "Detection complete",
            f"Carnivorous animals detected: {carnivores}\nTotal animals detected: {total}")

    # ---------- video ----------
    def upload_video(self):
        path = filedialog.askopenfilename(
            filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv *.wmv")])
        if not path:
            return
        capture = cv2.VideoCapture(path)
        success, frame = capture.read()
        capture.release()
        if not success:
            messagebox.showerror("Video error", "Could not read this video.")
            return
        self._reset_views()
        self.video_path, self.image_path = path, None
        self.original.show(frame)
        self.status.set("Video loaded. Click Start Video Detection.")
        self._set_buttons()

    def start_video(self):
        self.video_job = VideoProcessor(self._get_detector, self.video_path)
        self.video_job.start()
        self.status.set("Processing video. Counts shown are for the current frame.")
        self._set_buttons()
        self._poll_video(self.video_job)

    def stop_video(self):
        if self.video_job:
            self.video_job.stop()
            self.status.set("Stopping...")

    def _poll_video(self, job):
        if job is not self.video_job:
            return
        finished = not job.is_alive()  # check before reading the last frame
        try:
            frame, processed, detections = job.frames.get_nowait()
            self.original.show(frame)
            self.processed.show(processed)
            self._show_results(detections)
        except queue.Empty:
            pass
        if not finished:
            self.root.after(30, self._poll_video, job)
            return
        self.video_job = None
        self._set_buttons()
        if job.error:
            self.status.set("Video detection failed.")
            messagebox.showerror("Video error", str(job.error))
            return
        state = "stopped" if job.stop_event.is_set() else "finished"
        self.status.set(f"Video {state}. Saved to {job.saved_path or 'nothing'}")
        messagebox.showinfo(
            f"Video {state}",
            f"Most carnivorous animals in any one frame: {job.peak_carnivores}\n"
            f"Most animals in any one frame: {job.peak_total}\n"
            f"Frames processed: {job.frame_count}\n\n"
            "These are per-frame counts, not unique animals.")

    # ---------- reset and exit ----------
    def clear(self):
        if self.video_job:
            self.video_job.stop()
        self.video_job = self.image_job = None
        self.image_path = self.video_path = None
        self._reset_views()
        self.status.set("Cleared. Upload an image or a video to begin.")
        self._set_buttons()

    def exit_app(self):
        if self.video_job:
            self.video_job.stop()
            self.video_job.join(timeout=5)  # lets the output video close properly
            self.video_job = None
        self.root.destroy()
