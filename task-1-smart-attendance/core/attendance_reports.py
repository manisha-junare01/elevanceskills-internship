"""
attendance_reports.py
Read, summarise, export (Excel) and verify the daily attendance CSV files.
The GUI (Phase 9) uses the same functions.
"""

import csv
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from core.csv_store import (
    COLUMNS,
    ENCODING,
    AttendanceStorageError,
    AttendanceStore,
)
from core.student_registry import StudentRegistry
from utils.helpers import parse_hhmm

logger = logging.getLogger(__name__)

_FILE_PATTERN = re.compile(r"attendance_(\d{4}-\d{2}-\d{2})\.csv")
VALID_STATUSES = ("Present", "Absent")

GREEN_FILL = PatternFill("solid", fgColor="C6EFCE")
RED_FILL = PatternFill("solid", fgColor="FFC7CE")
HEADER_FILL = PatternFill("solid", fgColor="1F4E78")


def open_with_default_app(path: Path) -> None:
    """Open a file or folder with Windows' default program (Excel for CSV)."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} does not exist.")
    if not hasattr(os, "startfile"):
        raise OSError("Opening files this way is supported on Windows only.")
    os.startfile(str(path))  # noqa: S606 - local path chosen by this app


class AttendanceReports:
    def __init__(self, settings: dict, store: AttendanceStore,
                 registry: StudentRegistry) -> None:
        self.settings = settings
        self.store = store
        self.registry = registry
        self.exports_dir: Path = store.directory / "exports"

    # ---------- reading ----------
    @staticmethod
    def _check_date(date_text: str) -> None:
        try:
            datetime.strptime(date_text, "%Y-%m-%d")
        except ValueError as error:
            raise ValueError(
                f"'{date_text}' is not a valid date. Use YYYY-MM-DD, "
                "e.g. 2026-11-23.") from error

    def available_dates(self) -> List[str]:
        """Dates that have an attendance file, newest first."""
        if not self.store.directory.exists():
            return []
        dates = []
        for path in self.store.directory.glob("attendance_*.csv"):
            match = _FILE_PATTERN.fullmatch(path.name)
            if match:
                dates.append(match.group(1))
        return sorted(dates, reverse=True)

    @staticmethod
    def _summarise(date_text: str, rows: List[Dict[str, str]]) -> dict:
        statuses = [(r.get("Status") or "") for r in rows]
        return {
            "date": date_text,
            "present": statuses.count("Present"),
            "absent": statuses.count("Absent"),
            "total_rows": len(rows),
        }

    def day_summary(self, date_text: str) -> dict:
        self._check_date(date_text)
        return self._summarise(date_text, self.store.read(date_text))

    # ---------- Excel export ----------
    @staticmethod
    def _style_header(sheet) -> None:
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = HEADER_FILL
            cell.alignment = Alignment(horizontal="center")

    @staticmethod
    def _fit_columns(sheet) -> None:
        for index, column in enumerate(sheet.columns, start=1):
            longest = max((len(str(c.value)) for c in column
                           if c.value is not None), default=8)
            sheet.column_dimensions[get_column_letter(index)].width = (
                max(12, longest + 2))

    def _write_day_sheet(self, sheet, rows: List[Dict[str, str]]) -> None:
        sheet.append(COLUMNS)
        status_column = COLUMNS.index("Status") + 1
        for row in rows:
            sheet.append([row.get(column) or "" for column in COLUMNS])
            status = row.get("Status")
            fill = (GREEN_FILL if status == "Present"
                    else RED_FILL if status == "Absent" else None)
            if fill is not None:
                sheet.cell(row=sheet.max_row, column=status_column).fill = fill
        self._style_header(sheet)
        self._fit_columns(sheet)
        sheet.freeze_panes = "A2"

    def _write_summary_sheet(self, sheet, summaries: List[dict]) -> None:
        sheet.append(["Date", "Present", "Absent", "Total recorded"])
        for item in summaries:
            sheet.append([item["date"], item["present"], item["absent"],
                          item["total_rows"]])
        self._style_header(sheet)
        self._fit_columns(sheet)

    def _save(self, workbook: Workbook, path: Path) -> Path:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            workbook.save(str(path))
        except PermissionError as error:
            raise AttendanceStorageError(
                f"Cannot write {path.name}. If it is open in Excel, close it "
                "and try again.") from error
        except OSError as error:
            raise AttendanceStorageError(
                f"Could not write {path.name}: {error}") from error
        logger.info("Exported %s", path)
        return path

    def export_excel(self, date_text: str,
                     output_path: Optional[Path] = None) -> Path:
        """Export one day to .xlsx (sheets: Attendance, Summary)."""
        self._check_date(date_text)
        rows = self.store.read(date_text)
        if not rows:
            raise AttendanceStorageError(
                f"No attendance records found for {date_text}.")
        workbook = Workbook()
        attendance = workbook.active
        attendance.title = "Attendance"
        self._write_day_sheet(attendance, rows)
        self._write_summary_sheet(workbook.create_sheet("Summary"),
                                  [self._summarise(date_text, rows)])
        path = output_path or self.exports_dir / f"attendance_{date_text}.xlsx"
        return self._save(workbook, Path(path))

    def export_all_excel(self, output_path: Optional[Path] = None) -> Path:
        """Export every day to one workbook (Summary + one sheet per date)."""
        dates = sorted(self.available_dates())
        if not dates:
            raise AttendanceStorageError("No attendance files found.")
        workbook = Workbook()
        summary_sheet = workbook.active
        summary_sheet.title = "Summary"
        summaries = []
        for date_text in dates:
            rows = self.store.read(date_text)
            summaries.append(self._summarise(date_text, rows))
            self._write_day_sheet(workbook.create_sheet(date_text), rows)
        self._write_summary_sheet(summary_sheet, summaries)
        path = output_path or self.exports_dir / "attendance_all_days.xlsx"
        return self._save(workbook, Path(path))

    # ---------- verification ----------
    def verify_day(self, date_text: str) -> List[str]:
        """Return a list of problems found in one day's file (empty = OK)."""
        self._check_date(date_text)
        path = self.store.file_for(date_text)
        if not path.exists():
            return [f"No attendance file for {date_text}."]
        try:
            with open(path, "r", newline="", encoding=ENCODING) as file:
                reader = csv.DictReader(file)
                header = list(reader.fieldnames or [])
                rows = list(reader)
        except OSError as error:
            raise AttendanceStorageError(
                f"Could not read {path.name}: {error}") from error

        if header != COLUMNS:
            return [f"Wrong column headings: found {header}, "
                    f"expected {COLUMNS}."]

        names = {s["student_id"]: s["name"]
                 for s in self.registry.list_students()}
        window = self.settings["attendance_window"]
        start, end = parse_hhmm(window["start_time"]), parse_hhmm(window["end_time"])

        issues: List[str] = []
        seen = set()
        for number, row in enumerate(rows, start=2):   # line 1 is the header
            def get(column):
                return (row.get(column) or "").strip()

            where = f"line {number}"
            student_id, status = get("Student_ID"), get("Status")
            time_text = get("Time")

            if not student_id or not get("Name") or not get("Date"):
                issues.append(f"{where}: Student_ID, Name or Date is empty.")
            if student_id in seen:
                issues.append(f"{where}: duplicate record for {student_id}.")
            seen.add(student_id)

            if student_id and student_id not in names:
                issues.append(f"{where}: {student_id} is not a registered student.")
            elif student_id and get("Name") != names[student_id]:
                issues.append(f"{where}: name '{get('Name')}' differs from the "
                              f"registered name '{names[student_id]}'.")

            if get("Date") and get("Date") != date_text:
                issues.append(f"{where}: date {get('Date')} does not match the "
                              f"file date {date_text}.")

            if status not in VALID_STATUSES:
                issues.append(f"{where}: invalid status '{status}'.")
            elif status == "Present":
                if not time_text:
                    issues.append(f"{where}: Present row has no time.")
            elif time_text:
                issues.append(f"{where}: Absent row should not have a time.")

            if time_text:
                try:
                    moment = datetime.strptime(time_text, "%H:%M:%S").time()
                except ValueError:
                    issues.append(f"{where}: time '{time_text}' is not HH:MM:SS.")
                else:
                    if status == "Present" and not start <= moment < end:
                        issues.append(
                            f"{where}: time {time_text} is outside the "
                            f"attendance window {window['start_time']}-"
                            f"{window['end_time']} (current setting).")
        return issues