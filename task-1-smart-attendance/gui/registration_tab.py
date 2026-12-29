"""
registration_tab.py
Register students from the webcam (with consent) and add more images.
The capture loop runs on the GUI thread with after(), which is fine
because face detection is light. Nothing here uses the trained models.
"""

import logging
import tkinter as tk
from tkinter import ttk

from core.camera import Camera, CameraError
from core.dataset_collector import DatasetCollector
from core.face_detector import FaceDetector
from gui.widgets import bgr_to_photo, black_photo, fill_tree, make_tree

logger = logging.getLogger(__name__)

VIDEO_WIDTH = 480
VIDEO_HEIGHT = 360
STEP_MS = 15
TOO_FEW = 10     # the training script needs at least this many per student
ENOUGH = 40      # guidance only

CONSENT_TEXT = ("This person has agreed that their face images are stored only on "
                "this computer and used only for attendance.")

# ---------- UI theme (formal corporate look) ----------
UI_BG = "#F4F6F9"
UI_CARD = "#FFFFFF"
UI_NAVY = "#1F3A5F"
UI_TEXT = "#1E293B"
UI_MUTED = "#64748B"
UI_BORDER = "#D5DCE6"
UI_VIDEO_BG = "#0B1B2E"
UI_FONT = "Segoe UI"


def image_status(count: int) -> str:
    if count < TOO_FEW:
        return f"Too few (need {TOO_FEW}+)"
    if count < ENOUGH:
        return "Add more images"
    return "OK"


class RegistrationTab(ttk.Frame):
    def __init__(self, parent, app) -> None:
        super().__init__(parent)
        self.app = app
        self.context = app.context

        self.name_var = tk.StringVar()
        self.consent_var = tk.BooleanVar(value=False)
        self.pose_var = tk.StringVar(value="Not capturing")
        self.message_var = tk.StringVar(
            value="Enter a name, tick the consent box and press Register.")

        self._camera = None
        self._collector = None
        self._student_id = None
        self._is_new = False
        self._job = None
        self._photo = None
        self._blank = None

        self._build()
        self._clear_video()
        self.refresh_students()

    @property
    def is_capturing(self) -> bool:
        return self._camera is not None

    # ================= styling (UI only) =================
    @staticmethod
    def _apply_styles() -> None:
        style = ttk.Style()
        style.configure("RegCard.TFrame", background=UI_CARD)
        style.configure("RegCard.TLabelframe", background=UI_CARD,
                        bordercolor=UI_BORDER, lightcolor=UI_BORDER,
                        darkcolor=UI_BORDER, relief="solid", borderwidth=1)
        style.configure("RegCard.TLabelframe.Label", background=UI_BG,
                        foreground=UI_NAVY, font=(UI_FONT, 10, "bold"))
        style.configure("RegCard.TLabel", background=UI_CARD,
                        foreground=UI_TEXT, font=(UI_FONT, 10))
        style.configure("RegMuted.TLabel", background=UI_CARD,
                        foreground=UI_MUTED, font=(UI_FONT, 9))
        style.configure("RegCard.TCheckbutton", background=UI_CARD,
                        foreground=UI_TEXT, font=(UI_FONT, 9))
        style.configure("RegPose.TLabel", background=UI_BG,
                        foreground=UI_NAVY, font=(UI_FONT, 13, "bold"))
        style.configure("RegMsg.TLabel", background=UI_BG,
                        foreground=UI_TEXT, font=(UI_FONT, 10))

    # ================= layout =================
    def _build(self) -> None:
        self._apply_styles()
        left = ttk.Frame(self)
        left.grid(row=0, column=0, sticky="n", padx=(14, 8), pady=14)
        self.video_label = tk.Label(left, bg=UI_VIDEO_BG, fg="#9FB3C8",
                                    font=(UI_FONT, 14), compound="center", bd=0,
                                    highlightthickness=2,
                                    highlightbackground=UI_NAVY,
                                    highlightcolor=UI_NAVY)
        self.video_label.pack()
        ttk.Label(left, textvariable=self.pose_var,
                  style="RegPose.TLabel").pack(anchor="w", pady=(10, 0))
        self.progress = ttk.Progressbar(left, length=VIDEO_WIDTH, maximum=1, value=0)
        self.progress.pack(fill="x", pady=6)
        ttk.Label(left, textvariable=self.message_var, wraplength=VIDEO_WIDTH,
                  style="RegMsg.TLabel").pack(fill="x")
        row = ttk.Frame(left)
        row.pack(fill="x", pady=(10, 0))
        self.next_button = ttk.Button(row, text="Next pose (Space)", state="disabled",
                                      command=self.next_pose)
        self.next_button.pack(side="left", expand=True, fill="x", padx=(0, 5))
        self.stop_button = ttk.Button(row, text="Stop capture", state="disabled",
                                      command=self.stop_capture)
        self.stop_button.pack(side="left", expand=True, fill="x", padx=(5, 0))

        right = ttk.Frame(self)
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 14), pady=14)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        form = ttk.LabelFrame(right, text=" Register a new student ", padding=12,
                              style="RegCard.TLabelframe")
        form.grid(row=0, column=0, sticky="ew")
        form.columnconfigure(1, weight=1)
        ttk.Label(form, text="Full name", style="RegCard.TLabel").grid(
            row=0, column=0, sticky="w")
        self.name_entry = ttk.Entry(form, textvariable=self.name_var)
        self.name_entry.grid(row=0, column=1, sticky="ew", padx=(10, 0), pady=3)
        ttk.Checkbutton(form, text=CONSENT_TEXT, variable=self.consent_var,
                        style="RegCard.TCheckbutton").grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self.register_button = ttk.Button(form, text="Register and capture images",
                                          style="Start.TButton", command=self.start_new)
        self.register_button.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(12, 0))
        ttk.Label(form, style="RegMuted.TLabel", wraplength=380, text=(
            "Tips: sit 50-80 cm from the camera with light on your face. For each "
            "pose, hold it until the counter moves, move a little and change your "
            "expression. Press Next pose between poses.")).grid(
            row=3, column=0, columnspan=2, sticky="w", pady=(10, 0))

        students_box = ttk.LabelFrame(right, text=" Registered students ",
                                      style="RegCard.TLabelframe")
        students_box.grid(row=1, column=0, sticky="nsew", pady=(12, 0))
        self.tree = make_tree(students_box, (
            ("id", "Student ID", 95), ("name", "Name", 170), ("images", "Images", 60),
            ("registered", "Registered", 90), ("status", "Status", 130)), height=8)
        row = ttk.Frame(students_box, style="RegCard.TFrame")
        row.pack(fill="x", padx=6, pady=(0, 8))
        self.add_button = ttk.Button(row, text="Add more images to selected student",
                                     command=self.add_more)
        self.add_button.pack(side="left")
        ttk.Button(row, text="Refresh", command=self.refresh_students).pack(
            side="left", padx=8)

    def on_show(self) -> None:
        if not self.is_capturing:
            self.refresh_students()

    def refresh_students(self) -> None:
        rows = []
        for student in self.context.registry.list_students():
            count = self.context.registry.image_count(student["student_id"])
            rows.append((student["student_id"], student["name"], count,
                         student["registered_on"], image_status(count)))
        fill_tree(self.tree, rows)

    # ================= video =================
    def _clear_video(self) -> None:
        if self._blank is None:
            self._blank = black_photo(VIDEO_WIDTH, VIDEO_HEIGHT)
        self._photo = None
        self.video_label.configure(image=self._blank, text="Camera is off")

    def _set_capturing(self, active: bool) -> None:
        state = "disabled" if active else "normal"
        self.register_button.configure(state=state)
        self.add_button.configure(state=state)
        self.name_entry.configure(state=state)
        self.stop_button.configure(state="normal" if active else "disabled")
        self.next_button.configure(state="disabled")
        dashboard = self.app.dashboard
        if active:
            dashboard.start_button.configure(state="disabled")
        elif dashboard.controller is None:
            dashboard.start_button.configure(state="normal")

    # ================= starting =================
    def _can_use_camera(self) -> bool:
        if self.is_capturing:
            return False
        if self.app.dashboard.controller is not None:
            self.app.show_warning(
                "Camera in use",
                "Attendance is running and using the camera. "
                "Press Stop Attendance on the Dashboard first.")
            return False
        return True

    def start_new(self) -> None:
        if not self._can_use_camera():
            return
        if not self.consent_var.get():
            self.app.show_warning("Consent required",
                                  "Tick the consent box before registering a student.")
            return
        try:
            student = self.context.registry.add_student(self.name_var.get(),
                                                        consent_given=True)
        except ValueError as error:
            self.app.show_error("Cannot register", str(error))
            return
        self._begin_capture(student["student_id"], is_new=True)

    def add_more(self) -> None:
        if not self._can_use_camera():
            return
        selection = self.tree.selection()
        if not selection:
            self.app.show_warning("Select a student",
                                  "Click a student in the table first.")
            return
        self._begin_capture(self.tree.item(selection[0], "values")[0], is_new=False)

    def _begin_capture(self, student_id: str, is_new: bool) -> None:
        settings = self.context.settings
        camera = Camera(settings["camera_index"])
        try:
            camera.open()
            detector = FaceDetector.from_settings(settings)
            self._collector = DatasetCollector(
                folder=self.context.registry.student_folder(student_id),
                detector=detector,
                target_images=settings["face_recognition"]["images_per_student"],
                image_size=settings["face_recognition"]["image_size"])
        except Exception as error:  # noqa: BLE001 - camera or cascade problems
            camera.release()
            self._collector = None
            if is_new:
                self.context.registry.rollback_student(student_id)
            self.app.show_error("Cannot start capture", str(error))
            return

        self._camera = camera
        self._student_id = student_id
        self._is_new = is_new
        self.progress.configure(maximum=self._collector.target_images, value=0)
        self._set_capturing(True)
        self.next_button.focus_set()       # Space then presses Next pose
        self.app.set_status(f"Capturing images for {student_id}...", "info")
        self._step()

    # ================= capture loop =================
    def _step(self) -> None:
        if self._camera is None:
            return
        try:
            frame = self._camera.read()
            annotated, message = self._collector.process_frame(frame)
        except CameraError as error:
            self._finish(f"Camera error: {error}", "error")
            return
        except Exception:  # noqa: BLE001
            logger.exception("Capture failed")
            self._finish("Unexpected error while capturing. See logs/app.log.", "error")
            return

        collector = self._collector
        self._photo = bgr_to_photo(annotated, VIDEO_WIDTH, VIDEO_HEIGHT)
        self.video_label.configure(image=self._photo, text="")
        self.pose_var.set(collector.stage_text)
        self.progress.configure(value=collector.total_saved)
        self.message_var.set(
            f"{message}   ({collector.total_saved}/{collector.target_images})")
        self.next_button.configure(
            state="normal" if collector.waiting_for_next_stage else "disabled")

        if collector.done:
            self._finish("Collection complete.", "success")
            return
        self._job = self.after(STEP_MS, self._step)

    def next_pose(self) -> None:
        if self._collector is not None and self._collector.waiting_for_next_stage:
            self._collector.next_stage()
            self.next_button.configure(state="disabled")

    def stop_capture(self) -> None:
        if self.is_capturing:
            self._finish("Capture stopped.", "info")

    def _finish(self, reason: str, level: str = "info") -> None:
        if self._job is not None:
            self.after_cancel(self._job)
            self._job = None
        camera, collector = self._camera, self._collector
        student_id, is_new = self._student_id, self._is_new
        self._camera = self._collector = self._student_id = None
        if camera is not None:
            try:
                camera.release()
            except Exception:  # noqa: BLE001
                logger.exception("Could not release the camera")

        saved = collector.total_saved if collector is not None else 0
        registry = self.context.registry
        name = ""
        if student_id:
            try:
                name = registry.get_student(student_id)["name"]
            except KeyError:
                pass
        if is_new and student_id and saved == 0:
            registry.rollback_student(student_id)
            reason, level = "Registration cancelled: no images were captured.", "warning"

        self.progress.configure(value=0)
        self._set_capturing(False)
        self._clear_video()
        self.pose_var.set("Not capturing")
        self.message_var.set(reason)
        self.refresh_students()
        self.context.manager.refresh_students()
        self.app.dashboard.refresh_lists()
        self.app.set_status(reason, level)
        if saved > 0:
            self.app.show_info(
                "Capture finished",
                f"Saved {saved} image(s) for {name}.\n\nOpen the Training tab and "
                "train the face model so these images are used.")

    def shutdown(self) -> None:
        if self._job is not None:
            self.after_cancel(self._job)
            self._job = None
        if self._camera is not None:
            self._camera.release()
            self._camera = None