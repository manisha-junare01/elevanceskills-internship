"""
settings_tab.py
Edit the attendance time window and a few other settings. Changes are
validated, saved to config/settings.json and applied right away.
"""

import copy
import tkinter as tk
from tkinter import ttk

from config.settings import save_settings
from utils.helpers import parse_hhmm

DEFAULT_START = "09:30"
DEFAULT_END = "10:00"

# ---------- UI theme (formal corporate look) ----------
UI_BG = "#F4F6F9"
UI_CARD = "#FFFFFF"
UI_NAVY = "#1F3A5F"
UI_TEXT = "#1E293B"
UI_MUTED = "#64748B"
UI_BORDER = "#D5DCE6"
UI_FONT = "Segoe UI"


class SettingsTab(ttk.Frame):
    def __init__(self, parent, app) -> None:
        super().__init__(parent)
        self.app = app
        self.context = app.context

        self.start_var = tk.StringVar()
        self.end_var = tk.StringVar()
        self.threshold_var = tk.StringVar()
        self.camera_var = tk.StringVar()
        self.images_var = tk.StringVar()
        self.emotion_var = tk.BooleanVar()

        self._build()
        self.load_form()

    # ---------- styling (UI only) ----------
    @staticmethod
    def _apply_styles() -> None:
        style = ttk.Style()
        style.configure("SetCard.TLabelframe", background=UI_CARD,
                        bordercolor=UI_BORDER, lightcolor=UI_BORDER,
                        darkcolor=UI_BORDER, relief="solid", borderwidth=1)
        style.configure("SetCard.TLabelframe.Label", background=UI_BG,
                        foreground=UI_NAVY, font=(UI_FONT, 10, "bold"))
        style.configure("SetCard.TLabel", background=UI_CARD,
                        foreground=UI_TEXT, font=(UI_FONT, 10))
        style.configure("SetMuted.TLabel", background=UI_CARD,
                        foreground=UI_MUTED, font=(UI_FONT, 9))
        style.configure("SetNote.TLabel", background=UI_BG,
                        foreground=UI_MUTED, font=(UI_FONT, 9, "italic"))
        style.configure("SetTitle.TLabel", background=UI_BG,
                        foreground=UI_NAVY, font=(UI_FONT, 15, "bold"))
        style.configure("SetCard.TCheckbutton", background=UI_CARD,
                        foreground=UI_TEXT, font=(UI_FONT, 10))
        style.configure("SetCard.TSpinbox", fieldbackground=UI_CARD,
                        foreground=UI_TEXT, bordercolor=UI_BORDER,
                        arrowcolor=UI_NAVY, padding=4)

    def _build(self) -> None:
        self._apply_styles()
        wrapper = ttk.Frame(self, padding=24)
        wrapper.pack(anchor="nw")

        ttk.Label(wrapper, text="System Settings", style="SetTitle.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 12))

        window_box = ttk.LabelFrame(wrapper, text=" Attendance time window ",
                                    padding=14, style="SetCard.TLabelframe")
        window_box.grid(row=1, column=0, sticky="ew")
        ttk.Label(window_box, text="Start time", style="SetCard.TLabel").grid(
            row=0, column=0, sticky="w")
        ttk.Entry(window_box, textvariable=self.start_var, width=10).grid(
            row=0, column=1, padx=10, pady=4)
        ttk.Label(window_box, text="End time", style="SetCard.TLabel").grid(
            row=1, column=0, sticky="w")
        ttk.Entry(window_box, textvariable=self.end_var, width=10).grid(
            row=1, column=1, padx=10, pady=4)
        ttk.Label(window_box, text="24-hour HH:MM, for example 09:30 and 10:00. "
                  "Attendance is recorded from the start time up to, but not "
                  "including, the end time.", wraplength=380,
                  style="SetMuted.TLabel").grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(8, 0))

        recog_box = ttk.LabelFrame(wrapper, text=" Recognition ", padding=14,
                                   style="SetCard.TLabelframe")
        recog_box.grid(row=2, column=0, sticky="ew", pady=(14, 0))
        ttk.Label(recog_box, text="Match threshold", style="SetCard.TLabel").grid(
            row=0, column=0, sticky="w")
        ttk.Entry(recog_box, textvariable=self.threshold_var, width=10).grid(
            row=0, column=1, padx=10, pady=4)
        ttk.Label(recog_box, text="A face is accepted only if its distance is at or "
                  "below this number (lower distance = better match). Lower it if "
                  "other people are accepted, raise it if you are shown as Unknown. "
                  "Use the live demo and the training report to choose it.",
                  wraplength=380, style="SetMuted.TLabel").grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(4, 8))
        ttk.Checkbutton(recog_box, text="Detect emotions (needs the emotion model)",
                        variable=self.emotion_var,
                        style="SetCard.TCheckbutton").grid(
            row=2, column=0, columnspan=2, sticky="w")

        other_box = ttk.LabelFrame(wrapper, text=" Camera and registration ",
                                   padding=14, style="SetCard.TLabelframe")
        other_box.grid(row=3, column=0, sticky="ew", pady=(14, 0))
        ttk.Label(other_box, text="Camera number", style="SetCard.TLabel").grid(
            row=0, column=0, sticky="w")
        ttk.Spinbox(other_box, from_=0, to=5, textvariable=self.camera_var,
                    width=6).grid(row=0, column=1, padx=10, pady=4)
        ttk.Label(other_box, text="Images per student", style="SetCard.TLabel").grid(
            row=1, column=0, sticky="w")
        ttk.Spinbox(other_box, from_=10, to=200, textvariable=self.images_var,
                    width=6).grid(row=1, column=1, padx=10, pady=4)

        buttons = ttk.Frame(wrapper)
        buttons.grid(row=4, column=0, sticky="w", pady=(18, 0))
        ttk.Button(buttons, text="Save settings", style="Start.TButton",
                   command=self.save).pack(side="left")
        ttk.Button(buttons, text="Reset time window to 09:30 - 10:00",
                   command=self.reset_window).pack(side="left", padx=10)
        ttk.Button(buttons, text="Undo changes", command=self.load_form).pack(side="left")
        ttk.Label(wrapper, text="Changes apply from the next Start Attendance.",
                  style="SetNote.TLabel").grid(row=5, column=0, sticky="w", pady=(10, 0))

    # ---------- form <-> settings ----------
    def load_form(self) -> None:
        settings = self.context.settings
        self.start_var.set(settings["attendance_window"]["start_time"])
        self.end_var.set(settings["attendance_window"]["end_time"])
        self.threshold_var.set(str(settings["face_recognition"]["confidence_threshold"]))
        self.camera_var.set(str(settings["camera_index"]))
        self.images_var.set(str(settings["face_recognition"]["images_per_student"]))
        self.emotion_var.set(bool(settings["emotion"]["enabled"]))

    def reset_window(self) -> None:
        """Fill in the default times (not saved until you press Save)."""
        self.start_var.set(DEFAULT_START)
        self.end_var.set(DEFAULT_END)

    @staticmethod
    def _clean_time(text: str, label: str) -> str:
        try:
            return parse_hhmm(text).strftime("%H:%M")
        except ValueError as error:
            raise ValueError(f"{label}: {error}") from error

    @staticmethod
    def _number(text: str, convert, message: str):
        try:
            return convert(text.strip())
        except ValueError as error:
            raise ValueError(message) from error

    def _candidate(self) -> dict:
        candidate = copy.deepcopy(self.context.settings)
        window = candidate["attendance_window"]
        window["start_time"] = self._clean_time(self.start_var.get(), "Start time")
        window["end_time"] = self._clean_time(self.end_var.get(), "End time")
        candidate["face_recognition"]["confidence_threshold"] = self._number(
            self.threshold_var.get(), float, "Match threshold must be a number, e.g. 46.")
        candidate["face_recognition"]["images_per_student"] = self._number(
            self.images_var.get(), int, "Images per student must be a whole number.")
        candidate["camera_index"] = self._number(
            self.camera_var.get(), int, "Camera number must be a whole number (0, 1, ...).")
        candidate["emotion"]["enabled"] = bool(self.emotion_var.get())
        return candidate

    def save(self) -> None:
        if self.app.dashboard.controller is not None:
            self.app.show_warning(
                "Stop attendance first",
                "Settings cannot be changed while attendance is running. "
                "Press Stop Attendance, then save again.")
            return
        try:
            candidate = self._candidate()
            save_settings(candidate)       # validates, then writes settings.json
        except ValueError as error:
            self.app.show_error("Invalid settings", str(error))
            self.app.set_status("Settings were not saved.", "error")
            return
        except OSError as error:
            self.app.show_error("Cannot save settings", str(error))
            self.app.set_status("Settings were not saved.", "error")
            return

        # Apply to the live settings object that every part of the app shares
        live = self.context.settings
        for section in ("attendance_window", "face_recognition", "emotion"):
            live[section].update(candidate[section])
        live["camera_index"] = candidate["camera_index"]
        self.context.manager.reload_settings(live)
        self.load_form()                    # shows the cleaned values, e.g. 09:30
        self.app.set_status("Settings saved.", "success")
        self.app.show_info("Settings saved",
                           "The new settings are saved and will be used from the "
                           "next Start Attendance.")