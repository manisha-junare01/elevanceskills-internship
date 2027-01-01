import json
import queue
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from src.image_processor import ImageProcessor
from src.popup_manager import show_results, summary
from src.utils import ROOT
from src.video_processor import VideoProcessor


class App:
    def __init__(self, root):
        self.root = root
        self.processor = ImageProcessor()
        self.video = VideoProcessor(self.processor)
        self.path = self.kind = None
        self.polling = False
        root.title("AI-Based Drowsiness Detection and Age Prediction System")
        root.geometry("1200x720")
        root.minsize(900, 600)
        ttk.Label(root, text=root.title(), font=("Segoe UI", 18, "bold")).pack(pady=10)
        bar = ttk.Frame(root)
        bar.pack()
        for text, command in [
                ("Upload Image", lambda: self.upload("image")),
                ("Upload Video", lambda: self.upload("video")),
                ("Detect Image", self.detect_image),
                ("Start Video Detection", self.start_video),
                ("Stop Video Detection", self.video.stop),
                ("Clear/Reset", self.reset), ("Exit", self.close)]:
            ttk.Button(bar, text=text, command=command).pack(side="left", padx=4)
        self.counts = ttk.Label(root, font=("Segoe UI", 12))
        self.counts.pack(pady=8)
        self.details = tk.Text(root, height=8, state="disabled")
        self.details.pack(side="bottom", fill="x", padx=10, pady=10)
        area = ttk.Frame(root)
        area.pack(fill="both", expand=True, padx=10)
        self.views = []
        for column, title in enumerate(("Original", "Processed")):
            box = ttk.LabelFrame(area, text=title)
            box.grid(row=0, column=column, sticky="nsew", padx=5)
            box.pack_propagate(False)
            label = ttk.Label(box, anchor="center")
            label.pack(fill="both", expand=True)
            self.views.append(label)
            area.columnconfigure(column, weight=1, uniform="view")
        area.rowconfigure(0, weight=1)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.show_people([])

    def show(self, view, frame):
        label = self.views[view]
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image.thumbnail((max(label.winfo_width(), 300), max(label.winfo_height(), 250)))
        photo = ImageTk.PhotoImage(image)
        label.configure(image=photo)
        label.image = photo

    def show_people(self, people):
        asleep = sum(p["status"] == "SLEEPING" for p in people)
        awake = sum(p["status"] == "AWAKE" for p in people)
        self.counts.configure(
            text=f"Total: {len(people)}    Sleeping: {asleep}    Awake: {awake}")
        lines = [f"Person {p['person']}: {p['status']}, "
                 + ("Age Not Detected" if p["age"] is None else f"Age {p['age']}")
                 for p in people]
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        self.details.insert("end", "\n".join(lines))
        self.details.configure(state="disabled")

    def busy(self):
        if self.polling:
            messagebox.showwarning("Please wait", "Stop the video first.")
        return self.polling

    def upload(self, kind):
        if self.busy():
            return
        pattern = "*.jpg *.jpeg *.png *.bmp" if kind == "image" else "*.mp4 *.avi *.mov *.mkv"
        path = filedialog.askopenfilename(filetypes=[(kind.title(), pattern)])
        if not path:
            return
        self.reset()
        capture = cv2.VideoCapture(path)
        ok, frame = capture.read()
        capture.release()
        if not ok:
            messagebox.showerror("Error", "Cannot read this file.")
            return
        self.path, self.kind = path, kind
        self.show(0, frame)

    def detect_image(self):
        if self.busy():
            return
        if self.kind != "image":
            messagebox.showwarning("No image", "Upload an image first.")
            return
        try:
            capture = cv2.VideoCapture(self.path)
            ok, frame = capture.read()
            capture.release()
            if not ok:
                raise ValueError("Cannot read this image.")
            output, people = self.processor.process(frame)
            self.show(1, output)
            self.show_people(people)
            name = f"result_{int(time.time())}"
            for folder in ("images", "results"):
                (ROOT / "outputs" / folder).mkdir(parents=True, exist_ok=True)
            ok, data = cv2.imencode(".jpg", output)
            (ROOT / "outputs" / "images" / f"{name}.jpg").write_bytes(data.tobytes())
            report = {"summary": summary(people), "people": people}
            (ROOT / "outputs" / "results" / f"{name}.json").write_text(json.dumps(report, indent=2))
            show_results(people)
        except Exception as error:
            messagebox.showerror("Detection error", str(error))

    def start_video(self):
        if self.busy():
            return
        if self.kind != "video" or self.video.running():
            messagebox.showwarning("Not ready", "Upload a video (or wait a moment).")
            return
        self.video.start(self.path)
        self.polling = True
        self.poll()

    def poll(self):
        try:
            item = self.video.queue.get_nowait()
        except queue.Empty:
            item = None
        if item and item[0] == "frame":
            self.show(0, item[1])
            self.show(1, item[2])
            self.show_people(item[3])
        elif item and item[0] == "done":
            self.polling = False
            if item[2]:
                messagebox.showerror("Video error", item[2])
            else:
                show_results(item[1], "Frame with the most sleeping people:\n\n")
            return
        if self.video.stop_event.is_set() and not self.video.running():
            self.polling = False
            return
        self.root.after(15, self.poll)

    def reset(self):
        if self.busy():
            return
        self.path = self.kind = None
        for label in self.views:
            label.configure(image="")
            label.image = None
        self.show_people([])

    def close(self):
        self.video.stop()
        self.root.destroy()
