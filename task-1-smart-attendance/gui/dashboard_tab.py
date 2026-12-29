"""
dashboard_tab.py
The Dashboard: live webcam view, detected student, attendance status,
date/time, attendance window, Start/Stop, summary and the present /
not-yet-marked / absent lists.
"""

import logging
import tkinter as tk
from datetime import datetime
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

from core.attendance_manager import MARKED, STORAGE_ERROR, AttendanceError
from core.csv_store import AttendanceStorageError
from core.session_controller import SessionController
from utils.helpers import CLOSED, NOT_STARTED, OPEN, parse_hhmm

logger = logging.getLogger(__name__)

# If the window is too tall for your screen, reduce these two numbers
# (keep the 4:3 ratio, e.g. 480 x 360).
VIDEO_WIDTH = 560
VIDEO_HEIGHT = 420

POLL_MS = 30       # how often the GUI checks for new frames/events
CLOCK_MS = 500     # clock, window status and automatic Absent check

# ---------- UI theme (formal corporate look) ----------
UI_BG = "#F4F6F9"        # page background (light grey)
UI_CARD = "#FFFFFF"      # card / panel background
UI_NAVY = "#1F3A5F"      # primary colour
UI_TEXT = "#1E293B"      # normal text
UI_MUTED = "#64748B"     # secondary text
UI_BORDER = "#D5DCE6"    # borders
UI_ROW_ALT = "#EEF3F9"   # alternate table row
UI_VIDEO_BG = "#0B1B2E"  # video background
UI_FONT = "Segoe UI"

WINDOW_STYLES = {
    NOT_STARTED: ("NOT STARTED", "#B45309"),
    OPEN: ("OPEN - marking attendance", "#15803D"),
    CLOSED: ("CLOSED", "#B91C1C"),
}


def _format_delta(delta) -> str:
    total = max(int(delta.total_seconds()), 0)
    hours, rest = divmod(total, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class DashboardTab(ttk.Frame):
    def __init__(self, parent, app) -> None:
        super().__init__(parent, style="Dash.TFrame")
        self.app = app
        self.context = app.context
        self.controller = None            # SessionController while running

        self._photo = None                # keeps the video image alive
        self._blank = None
        self._stop_reason = "user"        # user / closed / error
        self._last_counts = None
        self._finalize_error_shown = False
        self._closing = False
        self._clock_job = None
        self._poll_job = None

        self._build()
        self._clear_video()
        self.refresh_lists()
        self._update_clock()
        self._poll()

    # ================= styling (UI only) =================
    @staticmethod
    def _apply_styles() -> None:
        style = ttk.Style()
        style.configure("Dash.TFrame", background=UI_BG)
        style.configure("Card.TFrame", background=UI_CARD)
        style.configure("Dash.TLabel", background=UI_BG, foreground=UI_TEXT,
                        font=(UI_FONT, 11))
        style.configure("Card.TLabel", background=UI_CARD, foreground=UI_TEXT,
                        font=(UI_FONT, 10))
        style.configure("Muted.TLabel", background=UI_CARD, foreground=UI_MUTED,
                        font=(UI_FONT, 10))
        style.configure("Value.TLabel", background=UI_CARD, foreground=UI_NAVY,
                        font=(UI_FONT, 10, "bold"))
        style.configure("Clock.TLabel", background=UI_CARD, foreground=UI_NAVY,
                        font=(UI_FONT, 22, "bold"))
        style.configure("Strong.TLabel", background=UI_CARD, foreground=UI_TEXT,
                        font=(UI_FONT, 11, "bold"))

        style.configure("Card.TLabelframe", background=UI_CARD,
                        bordercolor=UI_BORDER, lightcolor=UI_BORDER,
                        darkcolor=UI_BORDER, relief="solid", borderwidth=1)
        style.configure("Card.TLabelframe.Label", background=UI_BG,
                        foreground=UI_NAVY, font=(UI_FONT, 10, "bold"))

        style.configure("Dash.Treeview", background=UI_CARD,
                        fieldbackground=UI_CARD, foreground=UI_TEXT,
                        rowheight=26, font=(UI_FONT, 10),
                        bordercolor=UI_BORDER, borderwidth=0)
        style.configure("Dash.Treeview.Heading", background=UI_NAVY,
                        foreground="white", font=(UI_FONT, 10, "bold"),
                        relief="flat", padding=(6, 5))
        style.map("Dash.Treeview.Heading", background=[("active", "#2B4F7F")])
        style.map("Dash.Treeview",
                  background=[("selected", "#2B4F7F")],
                  foreground=[("selected", "white")])

    # ================= layout =================
    def _build(self) -> None:
        self._apply_styles()
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        # ---- left: video, buttons, message ----
        left = ttk.Frame(self, style="Dash.TFrame")
        left.grid(row=0, column=0, sticky="n", padx=(14, 8), pady=14)
        self.video_label = tk.Label(left, bg=UI_VIDEO_BG, fg="#9FB3C8",
                                    font=(UI_FONT, 14), compound="center", bd=0,
                                    highlightthickness=2,
                                    highlightbackground=UI_NAVY,
                                    highlightcolor=UI_NAVY)
        self.video_label.pack()

        buttons = ttk.Frame(left, style="Dash.TFrame")
        buttons.pack(fill="x", pady=(12, 0))
        self.start_button = ttk.Button(buttons, text="Start Attendance",
                                       style="Start.TButton",
                                       command=self.start_attendance)
        self.start_button.pack(side="left", expand=True, fill="x", padx=(0, 6))
        self.stop_button = ttk.Button(buttons, text="Stop Attendance",
                                      style="Stop.TButton", state="disabled",
                                      command=self.stop_attendance)
        self.stop_button.pack(side="left", expand=True, fill="x", padx=(6, 0))

        self.message_var = tk.StringVar(value="Press Start Attendance to begin.")
        ttk.Label(left, textvariable=self.message_var, wraplength=VIDEO_WIDTH,
                  style="Dash.TLabel").pack(fill="x", pady=(12, 0))

        # ---- right: information panels ----
        right = ttk.Frame(self, style="Dash.TFrame")
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 14), pady=14)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(3, weight=1)

        # row 0: date/time and attendance window side by side
        top_row = ttk.Frame(right, style="Dash.TFrame")
        top_row.grid(row=0, column=0, sticky="ew")
        top_row.columnconfigure(0, weight=1, uniform="top")
        top_row.columnconfigure(1, weight=1, uniform="top")

        clock_box = ttk.LabelFrame(top_row, text=" Date and time ",
                                   style="Card.TLabelframe", padding=(4, 2))
        clock_box.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        self.time_var = tk.StringVar()
        self.date_var = tk.StringVar()
        ttk.Label(clock_box, textvariable=self.time_var,
                  style="Clock.TLabel").pack(anchor="w", padx=10)
        ttk.Label(clock_box, textvariable=self.date_var,
                  style="Muted.TLabel").pack(anchor="w", padx=10, pady=(0, 6))

        window_box = ttk.LabelFrame(top_row, text=" Attendance window ",
                                    style="Card.TLabelframe", padding=(4, 2))
        window_box.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        self.window_range_var = tk.StringVar()
        self.countdown_var = tk.StringVar()
        ttk.Label(window_box, textvariable=self.window_range_var,
                  style="Strong.TLabel").pack(anchor="w", padx=10, pady=(4, 0))
        self.window_status_label = ttk.Label(window_box, text="",
                                             style="Strong.TLabel")
        self.window_status_label.pack(anchor="w", padx=10)
        ttk.Label(window_box, textvariable=self.countdown_var,
                  style="Muted.TLabel").pack(anchor="w", padx=10, pady=(0, 6))

        # row 1: detected student
        detect_box = ttk.LabelFrame(right, text=" Detected student ",
                                    style="Card.TLabelframe", padding=(4, 4))
        detect_box.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        detect_box.columnconfigure(1, weight=1)
        self.det_vars = {}
        for index, (key, title) in enumerate((
                ("name", "Name"), ("id", "Student ID"),
                ("distance", "Match distance"), ("emotion", "Emotion"),
                ("status", "Attendance"))):
            ttk.Label(detect_box, text=f"{title}:", style="Muted.TLabel").grid(
                row=index, column=0, sticky="w", padx=(10, 8), pady=1)
            var = tk.StringVar(value="-")
            self.det_vars[key] = var
            ttk.Label(detect_box, textvariable=var, wraplength=420,
                      style="Value.TLabel").grid(
                row=index, column=1, sticky="w", pady=1)

        # row 2: summary
        self.summary_var = tk.StringVar()
        summary_box = ttk.LabelFrame(right, text=" Attendance summary ",
                                     style="Card.TLabelframe", padding=(4, 2))
        summary_box.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        ttk.Label(summary_box, textvariable=self.summary_var,
                  style="Value.TLabel").pack(anchor="w", padx=10, pady=6)

        # row 3: the two tables side by side (they get all remaining height)
        tables = ttk.Frame(right, style="Dash.TFrame")
        tables.grid(row=3, column=0, sticky="nsew", pady=(10, 0))
        tables.rowconfigure(0, weight=1)
        tables.columnconfigure(0, weight=1, uniform="tbl")
        tables.columnconfigure(1, weight=1, uniform="tbl")

        self.present_frame = ttk.LabelFrame(tables, text=" Present students ",
                                            style="Card.TLabelframe")
        self.present_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        self.present_tree = self._make_tree(
            self.present_frame,
            (("name", "Name", 150), ("time", "Time", 70), ("emotion", "Emotion", 80)))

        self.pending_frame = ttk.LabelFrame(tables, text=" Not yet marked ",
                                            style="Card.TLabelframe")
        self.pending_frame.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        self.pending_tree = self._make_tree(
            self.pending_frame, (("name", "Name", 180), ("id", "Student ID", 110)))

    @staticmethod
    def _make_tree(parent, columns) -> ttk.Treeview:
        frame = ttk.Frame(parent, style="Card.TFrame")
        frame.pack(fill="both", expand=True, padx=6, pady=6)
        tree = ttk.Treeview(frame, columns=[c[0] for c in columns],
                            show="headings", height=4, style="Dash.Treeview")
        for key, title, width in columns:
            tree.heading(key, text=title)
            tree.column(key, width=width, anchor="w")
        tree.tag_configure("even", background=UI_CARD)
        tree.tag_configure("odd", background=UI_ROW_ALT)
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        return tree

    @staticmethod
    def _fill(tree, rows) -> None:
        tree.delete(*tree.get_children())
        for index, values in enumerate(rows):
            tag = "odd" if index % 2 else "even"
            tree.insert("", "end", values=values, tags=(tag,))

    # ================= video =================
    def _clear_video(self) -> None:
        if self._blank is None:
            self._blank = ImageTk.PhotoImage(
                Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), UI_VIDEO_BG))
        self._photo = None
        self.video_label.configure(image=self._blank, text="Camera is off")

    def _show_frame(self, bgr_image) -> None:
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb).resize((VIDEO_WIDTH, VIDEO_HEIGHT))
        self._photo = ImageTk.PhotoImage(image)
        self.video_label.configure(image=self._photo, text="")

    def _set_detection(self, name="-", student_id="-", distance="-",
                       emotion="-", status="-") -> None:
        for key, value in (("name", name), ("id", student_id),
                           ("distance", distance), ("emotion", emotion),
                           ("status", status)):
            self.det_vars[key].set(value)

    def _update_detection_panel(self, faces) -> None:
        if not faces:
            self._set_detection(status="No face detected")
            return
        face = faces[0]                      # the largest face
        extra = f" (+{len(faces) - 1} more)" if len(faces) > 1 else ""
        self._set_detection(
            name=face.name + extra,
            student_id=face.student_id or "-",
            distance=f"{face.distance:.0f}",
            emotion=face.emotion or "-",
            status=face.message)

    # ================= Start / Stop =================
    def start_attendance(self) -> None:
        if self.controller is not None:
            return
        try:
            status = self.context.manager.start_session()
        except AttendanceError as error:
            messagebox.showwarning("Cannot start", str(error))
            return
        except AttendanceStorageError as error:
            messagebox.showerror("Storage error", str(error))
            return

        if status == CLOSED:
            window = self.context.settings["attendance_window"]
            text = (f"The attendance window ({window['start_time']} to "
                    f"{window['end_time']}) has ended, so attendance cannot "
                    "be taken now.")
            messagebox.showinfo("Attendance closed", text)
            self.app.set_status(text, "warning")
            return

        self._stop_reason = "user"
        self.controller = SessionController(
            self.context.settings, self.context.manager, self.context.registry)
        self.controller.start()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.message_var.set("Loading models and opening the camera...")
        self.app.set_status("Starting attendance...", "info")

    def stop_attendance(self) -> None:
        if self.controller is None:
            return
        self.stop_button.configure(state="disabled")
        self.message_var.set("Stopping...")
        self.controller.stop()               # a "stopped" event follows

    def _on_stopped(self) -> None:
        self.controller = None
        self.context.manager.stop_session()
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self._clear_video()
        self._set_detection()
        if self._stop_reason == "user":
            self.message_var.set("Attendance stopped. Press Start Attendance to continue.")
            self.app.set_status("Attendance stopped.", "info")
        self._stop_reason = "user"
        self.refresh_lists()

    # ================= periodic work =================
    def _poll(self) -> None:
        if self._closing:
            return
        self._poll_job = self.after(POLL_MS, self._poll)
        controller = self.controller
        if controller is None:
            return
        for event in controller.poll_events():
            self._handle_event(event)
        if self.controller is None:          # a "stopped" event was handled
            return
        frame = controller.latest_frame()
        if frame is not None:
            self._show_frame(frame.image)
            self._update_detection_panel(frame.faces)

    def _handle_event(self, event) -> None:
        if event.kind == "status":
            self.message_var.set(event.message)
        elif event.kind == "ready":
            self.message_var.set(event.message)
            self.app.set_status("Attendance session running.", "success")
        elif event.kind == "result":
            result = event.result
            if result.outcome == MARKED:
                self.message_var.set(result.message)
                self.app.set_status(result.message, "success")
                self.refresh_lists()
            elif result.outcome == STORAGE_ERROR:
                self.message_var.set(result.message)
                self.app.set_status(result.message, "error")
        elif event.kind == "error":
            self._stop_reason = "error"
            self.message_var.set(event.message)
            self.app.set_status(event.message, "error")
            messagebox.showerror("Attendance error", event.message)
        elif event.kind == "stopped":
            self._on_stopped()

    def _update_clock(self) -> None:
        if self._closing:
            return
        self._clock_job = self.after(CLOCK_MS, self._update_clock)

        now = datetime.now()
        self.time_var.set(now.strftime("%I:%M:%S %p"))
        self.date_var.set(now.strftime("%A, %d %B %Y"))

        window = self.context.settings["attendance_window"]
        status = self.context.manager.window_status(now)
        text, color = WINDOW_STYLES[status]
        self.window_range_var.set(f"{window['start_time']} to {window['end_time']}")
        self.window_status_label.configure(text=text, foreground=color)
        self.countdown_var.set(self._countdown_text(now, status, window))

        self._check_finalization()
        self._refresh_summary()

    @staticmethod
    def _countdown_text(now, status, window) -> str:
        start = datetime.combine(now.date(), parse_hhmm(window["start_time"]))
        end = datetime.combine(now.date(), parse_hhmm(window["end_time"]))
        if status == NOT_STARTED:
            return f"Opens in {_format_delta(start - now)}"
        if status == OPEN:
            return f"Closes in {_format_delta(end - now)}"
        return "The attendance window has ended"

    def _check_finalization(self) -> None:
        """After the window closes, mark the remaining students Absent (once)."""
        try:
            rows = self.context.manager.tick()
        except AttendanceStorageError as error:
            if not self._finalize_error_shown:
                self._finalize_error_shown = True
                self.app.set_status(
                    f"Could not save the Absent records: {error} "
                    "It will retry automatically.", "error")
            return
        except Exception:  # noqa: BLE001
            logger.exception("Automatic finalization failed")
            return
        self._finalize_error_shown = False
        if rows is None:
            return

        self._stop_reason = "closed"
        if self.controller is not None:
            self.controller.stop()
        message = (f"Attendance closed. {len(rows)} student(s) marked Absent."
                   if rows else "Attendance closed. Everyone was present.")
        self.message_var.set(message)
        self.app.set_status(message, "info")
        self._refresh_summary(force=True)
        messagebox.showinfo(
            "Attendance closed",
            message + "\n\nThe records are saved in the attendance_records folder.")

    def _refresh_summary(self, force: bool = False) -> None:
        try:
            summary = self.context.manager.get_summary()
        except AttendanceStorageError:
            return
        self.summary_var.set(
            f"Registered {summary['total_registered']}   |   "
            f"Present {summary['present']}   |   "
            f"Not yet marked {summary['pending']}   |   "
            f"Absent {summary['absent']}")
        counts = (summary["present"], summary["absent"], summary["pending"],
                  summary["total_registered"], summary["finalized"])
        if force or counts != self._last_counts:
            self._last_counts = counts
            self.refresh_lists()

    def refresh_lists(self) -> None:
        manager = self.context.manager
        try:
            records = manager.get_records()
            summary = manager.get_summary()
            pending = manager.pending_students()
        except AttendanceStorageError as error:
            self.app.set_status(str(error), "error")
            return

        present = sorted((r for r in records if r.get("Status") == "Present"),
                         key=lambda r: r.get("Time") or "")
        self._fill(self.present_tree,
                   [(r["Name"], r["Time"], r.get("Emotion") or "-") for r in present])

        if summary["finalized"]:
            self.pending_frame.configure(text=" Absent students ")
            self._fill(self.pending_tree,
                       [(r["Name"], r["Student_ID"]) for r in records
                        if r.get("Status") == "Absent"])
        else:
            self.pending_frame.configure(text=" Not yet marked ")
            self._fill(self.pending_tree,
                       [(s["name"], s["student_id"]) for s in pending])

    # ================= shutdown =================
    def shutdown(self) -> None:
        self._closing = True
        for job in (self._clock_job, self._poll_job):
            if job is not None:
                try:
                    self.after_cancel(job)
                except tk.TclError:
                    pass
        if self.controller is not None:
            self.controller.stop()
            self.controller.join(timeout=3)