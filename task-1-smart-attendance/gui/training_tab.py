"""
training_tab.py
Train the face and emotion models. Training runs as a separate process
(python -m training.train_...), so the window never freezes and the output
is identical to running the command yourself.
"""

import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk

from config.settings import PROJECT_ROOT, resolve_path

FACE_MODULE = "training.train_face_model"
EMOTION_MODULE = "training.train_emotion_model"
MIN_IMAGES = 10          # same minimum as the training script
MAX_LOG_LINES = 2000

# ---------- UI theme (formal corporate look) ----------
UI_BG = "#F4F6F9"
UI_CARD = "#FFFFFF"
UI_NAVY = "#1F3A5F"
UI_TEXT = "#1E293B"
UI_MUTED = "#64748B"
UI_BORDER = "#D5DCE6"
UI_LOG_BG = "#0B1B2E"
UI_LOG_FG = "#D6E2F0"
UI_FONT = "Segoe UI"


class TrainingTab(ttk.Frame):
    def __init__(self, parent, app) -> None:
        super().__init__(parent)
        self.app = app
        self.context = app.context
        self.face_status_var = tk.StringVar()
        self.emotion_status_var = tk.StringVar()

        self._process = None
        self._lines = None
        self._poll_job = None
        self._cancelled = False
        self._module = ""

        self._build()
        self.refresh_status()

    @property
    def is_running(self) -> bool:
        return self._process is not None

    # ================= styling (UI only) =================
    @staticmethod
    def _apply_styles() -> None:
        style = ttk.Style()
        style.configure("TrnCard.TLabelframe", background=UI_CARD,
                        bordercolor=UI_BORDER, lightcolor=UI_BORDER,
                        darkcolor=UI_BORDER, relief="solid", borderwidth=1)
        style.configure("TrnCard.TLabelframe.Label", background=UI_BG,
                        foreground=UI_NAVY, font=(UI_FONT, 10, "bold"))
        style.configure("TrnCard.TLabel", background=UI_CARD,
                        foreground=UI_TEXT, font=(UI_FONT, 10))
        style.configure("TrnCard.TFrame", background=UI_CARD)

    # ================= layout =================
    def _build(self) -> None:
        self._apply_styles()
        wrapper = ttk.Frame(self, padding=16)
        wrapper.pack(fill="both", expand=True)

        face_box = ttk.LabelFrame(wrapper, text=" Face recognition model (LBPH) ",
                                  padding=12, style="TrnCard.TLabelframe")
        face_box.pack(fill="x")
        ttk.Label(face_box, textvariable=self.face_status_var, justify="left",
                  wraplength=900, style="TrnCard.TLabel").pack(anchor="w")

        emotion_box = ttk.LabelFrame(wrapper, text=" Emotion model (CNN) ",
                                     padding=12, style="TrnCard.TLabelframe")
        emotion_box.pack(fill="x", pady=(12, 0))
        ttk.Label(emotion_box, textvariable=self.emotion_status_var, justify="left",
                  wraplength=900, style="TrnCard.TLabel").pack(anchor="w")

        buttons = ttk.Frame(wrapper)
        buttons.pack(fill="x", pady=(14, 0))
        self.face_button = ttk.Button(buttons, text="Train Face Model",
                                      style="Start.TButton", command=self.train_face)
        self.face_button.pack(side="left")
        self.emotion_button = ttk.Button(buttons, text="Train Emotion Model (slow)",
                                         command=self.train_emotion)
        self.emotion_button.pack(side="left", padx=10)
        self.cancel_button = ttk.Button(buttons, text="Cancel training", state="disabled",
                                        style="Stop.TButton", command=self.cancel)
        self.cancel_button.pack(side="left")
        self.progress = ttk.Progressbar(buttons, mode="indeterminate", length=220)
        self.progress.pack(side="right")

        log_box = ttk.LabelFrame(wrapper, text=" Training output ",
                                 style="TrnCard.TLabelframe")
        log_box.pack(fill="both", expand=True, pady=(12, 0))
        inner = ttk.Frame(log_box, style="TrnCard.TFrame")
        inner.pack(fill="both", expand=True, padx=8, pady=8)
        self.log = tk.Text(inner, height=14, wrap="none", font=("Consolas", 9),
                           state="disabled", bg=UI_LOG_BG, fg=UI_LOG_FG,
                           insertbackground=UI_LOG_FG, relief="flat", bd=0,
                           padx=8, pady=6, highlightthickness=1,
                           highlightbackground=UI_BORDER,
                           highlightcolor=UI_NAVY)
        scrollbar = ttk.Scrollbar(inner, command=self.log.yview)
        self.log.configure(yscrollcommand=scrollbar.set)
        self.log.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def on_show(self) -> None:
        if not self.is_running:
            self.refresh_status()

    # ================= status text =================
    def _read_report(self, name: str):
        path = resolve_path(self.context.settings, "reports_dir") / name
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as file:
                return json.load(file)
        except (OSError, ValueError):
            return None

    def refresh_status(self) -> None:
        self.face_status_var.set(self._face_status())
        self.emotion_status_var.set(self._emotion_status())

    def _face_status(self) -> str:
        settings = self.context.settings
        if not resolve_path(settings, "face_model").exists():
            return ("Not trained yet. Register at least 2 students (10+ images each), "
                    "then press 'Train Face Model'.")
        report = self._read_report("face_model_report.json")
        if report is None:
            return "A model file exists, but no training report was found."
        try:
            students = report["students"]
            return "\n".join([
                f"Trained on: {report['trained_on']}",
                f"Students in the model: {len(students)} ({report['total_images']} images)",
                "Accuracy on held-out images (random split / stricter split): "
                f"{report['random_split']['accuracy'] * 100:.1f}% / "
                f"{report['sequential_split']['accuracy'] * 100:.1f}%  "
                "(small test set: see the report in the reports folder)",
                f"Suggested threshold at training time: {report['suggested_threshold']}"
                f"   |   Threshold in Settings now: "
                f"{settings['face_recognition']['confidence_threshold']}",
                self._retrain_hint(students),
            ])
        except KeyError:
            return "The training report is incomplete. Train the model again."

    def _retrain_hint(self, trained: dict) -> str:
        registry = self.context.registry
        current = {s["student_id"]: registry.image_count(s["student_id"])
                   for s in registry.list_students()}
        ready = {sid: count for sid, count in current.items() if count >= MIN_IMAGES}
        if set(ready) != set(trained):
            return "RETRAIN NEEDED: the registered students differ from the trained model."
        if any(ready[sid] != trained[sid] for sid in ready):
            return "RETRAIN RECOMMENDED: images were added or removed since training."
        return "The model is up to date with the registered students."

    def _emotion_status(self) -> str:
        if not resolve_path(self.context.settings, "emotion_model").exists():
            return "Not trained yet."
        report = self._read_report("emotion_model_report.json")
        if report is None:
            return "A model file exists, but no training report was found."
        try:
            text = (f"Trained on: {report['trained_on']}\n"
                    f"Test accuracy: {report['test_accuracy'] * 100:.1f}% on "
                    f"{report['test_images']} FER-2013 test images")
            if report.get("quick_mode"):
                text += ("\nWARNING: this model came from a quick test run. "
                         "Run the full training.")
            return text
        except KeyError:
            return "The training report is incomplete."

    # ================= running a training process =================
    def train_face(self) -> None:
        self._start(FACE_MODULE, "Train Face Model")

    def train_emotion(self) -> None:
        self._start(
            EMOTION_MODULE, "Train Emotion Model",
            warning=("Training the emotion model on the CPU takes a long time "
                     "(about 35 minutes in your last full run). The current "
                     "emotion model will be REPLACED. Continue?"))

    def _start(self, module: str, title: str, warning: str = None) -> None:
        if self.is_running:
            return
        if self.app.dashboard.controller is not None or self.app.registration.is_capturing:
            self.app.show_warning(
                "Busy", "Stop attendance or the registration capture before training.")
            return
        if warning and not self.app.ask_yes_no(title, warning):
            return

        environment = os.environ.copy()
        environment["PYTHONIOENCODING"] = "utf-8"
        environment["PYTHONUNBUFFERED"] = "1"
        try:
            self._process = subprocess.Popen(
                [sys.executable, "-m", module], cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                encoding="utf-8", errors="replace", env=environment,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as error:
            self._process = None
            self.app.show_error("Cannot start training", str(error))
            return

        self._module = module
        self._cancelled = False
        self._clear_log()
        self._append(f"=== {title} ===\n")
        self._lines = queue.Queue()
        threading.Thread(target=self._reader, args=(self._process, self._lines),
                         daemon=True).start()
        self._set_running(True)
        self.app.set_status(f"{title} is running...", "info")
        self._poll_job = self.after(100, self._poll)

    @staticmethod
    def _reader(process, lines) -> None:
        """Runs on a helper thread: forwards the process output to a queue."""
        try:
            for line in process.stdout:
                lines.put(line)
        except Exception:  # noqa: BLE001
            pass
        finally:
            process.wait()
            lines.put(None)                  # marks the end

    def _poll(self) -> None:
        if self._lines is None:
            return
        finished = False
        for _ in range(300):
            try:
                item = self._lines.get_nowait()
            except queue.Empty:
                break
            if item is None:
                finished = True
                break
            self._append(item)
        if finished:
            self._finish()
        else:
            self._poll_job = self.after(100, self._poll)

    def _finish(self) -> None:
        code = self._process.poll() if self._process is not None else None
        module = self._module
        self._process = None
        self._lines = None
        self._set_running(False)
        self.refresh_status()

        if self._cancelled:
            self.app.set_status("Training was cancelled.", "warning")
            return
        if code != 0:
            self.app.set_status("Training failed. See the output below.", "error")
            self.app.show_error("Training failed",
                                "The training process reported an error. "
                                "Read the output at the bottom of this tab.")
            return

        self.app.set_status("Training finished.", "success")
        if module == FACE_MODULE:
            report = self._read_report("face_model_report.json") or {}
            suggestion = report.get("suggested_threshold")
            extra = (f"\n\nThe training report suggests a match threshold of "
                     f"{suggestion}. You can set it in the Settings tab."
                     if suggestion is not None else "")
            self.app.show_info(
                "Training finished",
                "The new face model will be used the next time you press "
                "Start Attendance." + extra)
        else:
            self.app.show_info(
                "Training finished",
                "The new emotion model will be used the next time you press "
                "Start Attendance.")

    def cancel(self) -> None:
        if self._process is not None:
            self._cancelled = True
            self._process.terminate()
            self._append("\n--- Cancel requested ---\n")

    def shutdown(self) -> None:
        if self._poll_job is not None:
            try:
                self.after_cancel(self._poll_job)
            except tk.TclError:
                pass
        if self._process is not None:
            self._process.terminate()

    # ================= small helpers =================
    def _set_running(self, running: bool) -> None:
        self.face_button.configure(state="disabled" if running else "normal")
        self.emotion_button.configure(state="disabled" if running else "normal")
        self.cancel_button.configure(state="normal" if running else "disabled")
        if running:
            self.progress.start(15)
        else:
            self.progress.stop()

    def _clear_log(self) -> None:
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

    def _append(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text)
        lines = int(self.log.index("end-1c").split(".")[0])
        if lines > MAX_LOG_LINES:
            self.log.delete("1.0", f"{lines - MAX_LOG_LINES}.0")
        self.log.see("end")
        self.log.configure(state="disabled")