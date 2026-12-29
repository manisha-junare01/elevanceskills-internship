"""
records_tab.py
View attendance records by date, see summaries, export to Excel,
verify the files and calculate Absent students.
"""

import tkinter as tk
from tkinter import ttk

from core.attendance_manager import AttendanceError
from core.attendance_reports import open_with_default_app
from core.csv_store import AttendanceStorageError
from gui.widgets import fill_tree, make_tree
from utils.helpers import today_str

KEYS = ("Student_ID", "Name", "Date", "Time", "Status", "Emotion")

# ---------- UI theme (formal corporate look) ----------
UI_BG = "#F4F6F9"
UI_CARD = "#FFFFFF"
UI_NAVY = "#1F3A5F"
UI_TEAL = "#0E9AA7"
UI_TEXT = "#1E293B"
UI_MUTED = "#64748B"
UI_BORDER = "#D5DCE6"
UI_FONT = "Segoe UI"
ROW_PRESENT = "#E7F6EC"
ROW_ABSENT = "#FDECEC"


class RecordsTab(ttk.Frame):
    def __init__(self, parent, app) -> None:
        super().__init__(parent)
        self.app = app
        self.context = app.context
        self.date_var = tk.StringVar(value=today_str())
        self.summary_var = tk.StringVar()
        self._build()
        self.refresh()

    # ---------- styling (UI only) ----------
    @staticmethod
    def _apply_styles() -> None:
        style = ttk.Style()
        style.configure("RecBar.TFrame", background=UI_CARD,
                        bordercolor=UI_BORDER, lightcolor=UI_BORDER,
                        darkcolor=UI_BORDER, relief="solid", borderwidth=1)
        style.configure("RecBar.TLabel", background=UI_CARD,
                        foreground=UI_NAVY, font=(UI_FONT, 10, "bold"))
        style.configure("RecCard.TLabelframe", background=UI_CARD,
                        bordercolor=UI_BORDER, lightcolor=UI_BORDER,
                        darkcolor=UI_BORDER, relief="solid", borderwidth=1)
        style.configure("RecCard.TLabelframe.Label", background=UI_CARD,
                        foreground=UI_NAVY, font=(UI_FONT, 10, "bold"))
        style.configure("RecValue.TLabel", background=UI_CARD,
                        foreground=UI_NAVY, font=(UI_FONT, 10, "bold"))
        style.configure("Accent.TButton", font=(UI_FONT, 10, "bold"),
                        padding=(14, 7), foreground="white",
                        background=UI_TEAL, borderwidth=0, relief="flat")
        style.map("Accent.TButton",
                  background=[("disabled", "#CBD5E1"), ("pressed", "#0A7580"),
                              ("active", "#12AEBB")],
                  foreground=[("disabled", "#94A3B8")])

    # ---------- layout ----------
    def _build(self) -> None:
        self._apply_styles()
        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(1, weight=1)

        top = ttk.Frame(self, style="RecBar.TFrame", padding=(10, 8))
        top.grid(row=0, column=0, columnspan=2, sticky="ew", padx=14, pady=(14, 8))
        ttk.Label(top, text="Date:", style="RecBar.TLabel").pack(side="left")
        self.date_combo = ttk.Combobox(top, textvariable=self.date_var,
                                       state="readonly", width=12)
        self.date_combo.pack(side="left", padx=(6, 14))
        self.date_combo.bind("<<ComboboxSelected>>",
                             lambda _event: self._load_day(self._selected_date()))
        for text, command in (("Refresh", self.refresh),
                              ("Export to Excel", self.export_day),
                              ("Export all days", self.export_all),
                              ("Open CSV", self.open_csv),
                              ("Open folder", self.open_folder),
                              ("Verify", self.verify_day)):
            ttk.Button(top, text=text, command=command).pack(side="left", padx=3)
        ttk.Button(top, text="Calculate Absent for today",
                   style="Accent.TButton",
                   command=self.finalize_today).pack(side="right")

        records_box = ttk.LabelFrame(self, text=" Attendance records ",
                                     style="RecCard.TLabelframe")
        records_box.grid(row=1, column=0, sticky="nsew", padx=(14, 8), pady=(0, 14))
        self.tree = make_tree(records_box, (
            ("Student_ID", "Student ID", 95), ("Name", "Name", 170),
            ("Date", "Date", 90), ("Time", "Time", 80),
            ("Status", "Status", 80), ("Emotion", "Emotion", 80)), height=16)
        self.tree.tag_configure("Present", background=ROW_PRESENT)
        self.tree.tag_configure("Absent", background=ROW_ABSENT)

        side = ttk.Frame(self)
        side.grid(row=1, column=1, sticky="nsew", padx=(8, 14), pady=(0, 14))
        side.rowconfigure(1, weight=1)
        side.columnconfigure(0, weight=1)
        summary_box = ttk.LabelFrame(side, text=" Summary of the selected date ",
                                     style="RecCard.TLabelframe")
        summary_box.grid(row=0, column=0, sticky="ew")
        ttk.Label(summary_box, textvariable=self.summary_var,
                  style="RecValue.TLabel", justify="left").pack(
            anchor="w", padx=12, pady=10)
        all_box = ttk.LabelFrame(side, text=" All days (double-click to open) ",
                                 style="RecCard.TLabelframe")
        all_box.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
        self.all_tree = make_tree(all_box, (
            ("date", "Date", 90), ("present", "Present", 60), ("absent", "Absent", 60)),
            height=10)
        self.all_tree.bind("<Double-1>", self._pick_day)

    # ---------- loading ----------
    def on_show(self) -> None:
        self.refresh()

    def _selected_date(self) -> str:
        return self.date_var.get().strip()

    def refresh(self) -> None:
        dates = self.context.reports.available_dates()
        today = today_str()
        if today not in dates:
            dates.insert(0, today)
        self.date_combo["values"] = dates
        if self._selected_date() not in dates:
            self.date_var.set(today)
        self._load_day(self._selected_date())
        self._load_all_days()

    def _load_day(self, date_text: str) -> None:
        try:
            rows = self.context.store.read(date_text)
        except AttendanceStorageError as error:
            self.app.show_error("Cannot read records", str(error))
            rows = []
        fill_tree(self.tree,
                  [tuple(row.get(key) or "" for key in KEYS) for row in rows],
                  tags=[row.get("Status") or "" for row in rows])
        present = sum(1 for r in rows if r.get("Status") == "Present")
        absent = sum(1 for r in rows if r.get("Status") == "Absent")
        if rows:
            self.summary_var.set(f"{date_text}\nPresent {present}   |   Absent {absent}"
                                 f"\nTotal rows {len(rows)}")
        else:
            self.summary_var.set(f"{date_text}\nNo records for this date.")

    def _load_all_days(self) -> None:
        rows = []
        for day in self.context.reports.available_dates():
            try:
                summary = self.context.reports.day_summary(day)
            except (AttendanceStorageError, ValueError):
                continue
            rows.append((day, summary["present"], summary["absent"]))
        fill_tree(self.all_tree, rows)

    def _pick_day(self, _event) -> None:
        selection = self.all_tree.selection()
        if selection:
            self.date_var.set(self.all_tree.item(selection[0], "values")[0])
            self._load_day(self._selected_date())

    # ---------- actions ----------
    def _open(self, path) -> None:
        try:
            open_with_default_app(path)
        except (FileNotFoundError, OSError) as error:
            self.app.show_error("Cannot open", str(error))

    def _after_export(self, path) -> None:
        self.app.set_status(f"Exported to {path}", "success")
        if self.app.ask_yes_no("Export finished",
                               f"Saved to:\n{path}\n\nOpen it now?"):
            self._open(path)

    def export_day(self) -> None:
        try:
            path = self.context.reports.export_excel(self._selected_date())
        except (ValueError, AttendanceStorageError) as error:
            self.app.show_error("Export failed", str(error))
            return
        self._after_export(path)

    def export_all(self) -> None:
        try:
            path = self.context.reports.export_all_excel()
        except (ValueError, AttendanceStorageError) as error:
            self.app.show_error("Export failed", str(error))
            return
        self._after_export(path)

    def open_csv(self) -> None:
        path = self.context.store.file_for(self._selected_date())
        if not path.exists():
            self.app.show_warning("No file", "There is no attendance file for "
                                  f"{self._selected_date()} yet.")
            return
        self._open(path)

    def open_folder(self) -> None:
        self._open(self.context.store.directory)

    def verify_day(self) -> None:
        date_text = self._selected_date()
        try:
            issues = self.context.reports.verify_day(date_text)
        except (ValueError, AttendanceStorageError) as error:
            self.app.show_error("Verification failed", str(error))
            return
        if not issues:
            self.app.show_info("Verification", f"{date_text}: no problems found.")
        else:
            self.app.show_text(
                f"Verification: {date_text}",
                f"{len(issues)} problem(s) found:\n\n"
                + "\n".join(f"- {issue}" for issue in issues))

    def finalize_today(self) -> None:
        if not self.app.ask_yes_no(
                "Calculate Absent",
                "Mark every registered student who has no record today as Absent?\n\n"
                "This is only allowed after the attendance window has ended."):
            return
        try:
            rows = self.context.manager.finalize_session()
        except AttendanceError as error:
            self.app.show_warning("Not allowed yet", str(error))
            return
        except AttendanceStorageError as error:
            self.app.show_error("Could not save", str(error))
            return
        if self.app.dashboard.controller is not None:
            self.app.dashboard.stop_attendance()
        message = (f"{len(rows)} student(s) marked Absent." if rows
                   else "Nobody to mark Absent: everyone has a record.")
        self.app.set_status(message, "success")
        self.app.show_info("Attendance finalized", message)
        self.refresh()
        self.app.dashboard.refresh_lists()