import json
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from image_processor import ImageProcessor
from nationality_manager import CHOICES
from utils import path, read_image


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Nationality Information, Emotion, Age and Dress Colour System")
        self.geometry("920x620")
        self.minsize(820, 560)
        ttk.Style().theme_use("clam")
        self.processor = ImageProcessor()
        self.file = self.result = self.shown = None

        ttk.Label(self, text="AI Person Image Analyser", font=("Segoe UI", 20, "bold")).pack(pady=10)
        bar = ttk.Frame(self)
        bar.pack(pady=5)
        ttk.Button(bar, text="Upload Image", command=self.upload).pack(side="left", padx=5)
        ttk.Label(bar, text="Nationality (you provide):").pack(side="left", padx=5)
        self.nationality = ttk.Combobox(bar, values=CHOICES, width=28)
        self.nationality.pack(side="left")
        for text, command in [("Analyse", self.analyse), ("Save Result", self.save),
                              ("Clear", self.clear), ("Exit", self.destroy)]:
            ttk.Button(bar, text=text, command=command).pack(side="left", padx=4)

        body = ttk.Frame(self, padding=10)
        body.pack(fill="both", expand=True)
        self.preview = ttk.Label(body, text="No image uploaded", anchor="center", relief="solid")
        self.preview.pack(side="left", fill="both", expand=True)
        panel = ttk.LabelFrame(body, text="Results", padding=15)
        panel.pack(side="right", fill="y", padx=(10, 0))
        self.output = ttk.Label(panel, width=30, wraplength=250, font=("Segoe UI", 12), justify="left")
        self.output.pack(anchor="nw")
        ttk.Label(self, text="Age and emotion are model estimates and can be wrong.").pack(pady=5)

    def show(self, bgr):
        self.shown = bgr
        picture = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        picture.thumbnail((560, 440))
        self.photo = ImageTk.PhotoImage(picture)
        self.preview.config(image=self.photo, text="")

    def upload(self):
        file = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if not file:
            return
        try:
            image = read_image(file)
        except (OSError, ValueError) as error:
            messagebox.showerror("Error", str(error))
            return
        self.clear()
        self.file = file
        self.show(image)

    def analyse(self):
        if not self.file:
            messagebox.showwarning("No image", "Upload an image first.")
            return
        self.result = None
        self.output.config(text="")
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            self.result, (x, y, w, h) = self.processor.analyse(self.file, self.nationality.get())
            image = read_image(self.file)
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), max(2, image.shape[1] // 300))
            self.show(image)
            self.output.config(text="\n\n".join(f"{k}: {v}" for k, v in self.result.items()))
        except Exception as error:  # show any failure to the user instead of crashing
            messagebox.showerror("Could not analyse", str(error))
        finally:
            self.config(cursor="")

    def save(self):
        if not self.result:
            messagebox.showwarning("Nothing to save", "Analyse an image first.")
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        try:
            for key in ("results", "images"):
                path(key).mkdir(parents=True, exist_ok=True)
            (path("results") / f"{stamp}.json").write_text(json.dumps(self.result, indent=2), encoding="utf-8")
            Image.fromarray(cv2.cvtColor(self.shown, cv2.COLOR_BGR2RGB)).save(path("images") / f"{stamp}.png")
            messagebox.showinfo("Saved", "Saved in the outputs folder.")
        except OSError as error:
            messagebox.showerror("Error", str(error))

    def clear(self):
        self.file = self.result = self.shown = None
        self.nationality.set("")
        self.preview.config(image="", text="No image uploaded")
        self.output.config(text="")
