"""
test_attendance_reports.py
Tests listing, Excel export and verification with a temporary folder.

Run from the project root:
    python -m utils.test_attendance_reports
"""

import tempfile
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.workbook import Workbook

from core.attendance_manager import AttendanceManager
from core.attendance_reports import AttendanceReports
from core.csv_store import COLUMNS, AttendanceStorageError
from utils.test_attendance_manager import at, make_environment, sightings


def check(label: str, condition: bool) -> bool:
    print(f"[{'PASS' if condition else 'FAIL'}] {label}")
    return bool(condition)


def row(student_id, name, date, time, status):
    return {"Student_ID": student_id, "Name": name, "Date": date,
            "Time": time, "Status": status, "Emotion": ""}


def has(issues, text) -> bool:
    return any(text in issue for issue in issues)


def raises(error_type, function) -> bool:
    try:
        function()
    except error_type:
        return True
    return False


def main() -> int:
    results = []
    names = ["Test Student One", "Test Student Two", "Test Student Three"]

    # ignore_cleanup_errors: Windows may keep a file locked for a moment
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        settings, registry, store = make_environment(temp, names)

        # Day 1: students 1 and 2 present, 3 absent. Day 2: 3 present, 1 and 2 absent.
        day1 = AttendanceManager(settings, registry, store)
        day1.start_session(at(23, 9, 31))
        sightings(day1, "Student_001", ["happy"] * 5, at(23, 9, 31))
        sightings(day1, "Student_002", ["sad"] * 5, at(23, 9, 40))
        day1.tick(at(23, 10, 1))
        day2 = AttendanceManager(settings, registry, store)
        day2.start_session(at(24, 9, 32))
        sightings(day2, "Student_003", ["neutral"] * 5, at(24, 9, 32))
        day2.tick(at(24, 10, 1))

        reports = AttendanceReports(settings, store, registry)

        # ---- listing and summary ----
        results.append(check("Dates listed newest first",
                             reports.available_dates() == ["2026-11-24", "2026-11-23"]))
        summary = reports.day_summary("2026-11-23")
        results.append(check("Day summary: 2 present, 1 absent",
                             (summary["present"], summary["absent"]) == (2, 1)))
        results.append(check("Clean files pass verification",
                             reports.verify_day("2026-11-23") == []
                             and reports.verify_day("2026-11-24") == []))

        # ---- single-day Excel export ----
        path = reports.export_excel("2026-11-23")
        results.append(check("Excel file created in the exports folder",
                             path.exists() and path.suffix == ".xlsx"
                             and path.parent == reports.exports_dir))
        workbook = load_workbook(path)
        try:
            sheet = workbook["Attendance"]
            header = [cell.value for cell in sheet[1]]
            results.append(check("Excel header matches the CSV columns and has 3 data rows",
                                 header == COLUMNS and sheet.max_row == 4))
            status_column = COLUMNS.index("Status") + 1
            fills = {sheet.cell(r, status_column).value:
                     sheet.cell(r, status_column).fill.fgColor.rgb
                     for r in range(2, sheet.max_row + 1)}
            results.append(check("Present is green, Absent is red",
                                 fills["Present"].endswith("C6EFCE")
                                 and fills["Absent"].endswith("FFC7CE")))
            summary_row = [cell.value for cell in workbook["Summary"][2]]
            results.append(check("Summary sheet has the correct counts",
                                 summary_row == ["2026-11-23", 2, 1, 3]))
        finally:
            workbook.close()   # release the file so Windows can delete it

        # ---- all-days export ----
        everything = load_workbook(reports.export_all_excel())
        try:
            results.append(check("All-days workbook: Summary + one sheet per date",
                                 everything.sheetnames == ["Summary", "2026-11-23", "2026-11-24"]
                                 and everything["Summary"].max_row == 3))
        finally:
            everything.close()

        # ---- errors ----
        results.append(check("Export of a date with no records is refused",
                             raises(AttendanceStorageError,
                                    lambda: reports.export_excel("2026-12-01"))))
        results.append(check("Invalid date format is refused",
                             raises(ValueError,
                                    lambda: reports.export_excel("23-11-2026"))))
        original_save = Workbook.save

        def locked(self, *args, **kwargs):
            raise PermissionError("locked by Excel")

        Workbook.save = locked
        try:
            blocked = raises(AttendanceStorageError,
                             lambda: reports.export_excel("2026-11-23"))
        finally:
            Workbook.save = original_save
        results.append(check("Export while the .xlsx is open in Excel gives a clear error",
                             blocked))

        # ---- verification catches problems ----
        store.append("2026-11-25", [
            row("Student_001", "Test Student One", "2026-11-25", "09:31:00", "Present"),
            row("Student_001", "Test Student One", "2026-11-25", "09:32:00", "Present"),
            row("Student_999", "Ghost", "2026-11-25", "09:33:00", "Present"),
            row("Student_002", "Test Student Two", "2026-11-20", "09:34:00", "Present"),
            row("Student_003", "Test Student Three", "2026-11-25", "09:35:00", "Maybe"),
        ])
        issues = reports.verify_day("2026-11-25")
        results.append(check("Verify finds a duplicate record", has(issues, "duplicate record")))
        results.append(check("Verify finds an unregistered student",
                             has(issues, "not a registered student")))
        results.append(check("Verify finds a date that does not match the file",
                             has(issues, "does not match the file date")))
        results.append(check("Verify finds an invalid status", has(issues, "invalid status")))

        store.append("2026-11-26", [
            row("Student_001", "Test Student One", "2026-11-26", "11:00:00", "Present"),
            row("Student_002", "Test Student Two", "2026-11-26", "09:40:00", "Absent"),
            row("Student_003", "Test Student Three", "2026-11-26", "", "Present"),
        ])
        issues = reports.verify_day("2026-11-26")
        results.append(check("Verify finds a time outside the window",
                             has(issues, "outside the attendance window")))
        results.append(check("Verify finds an Absent row with a time",
                             has(issues, "Absent row should not have a time")))
        results.append(check("Verify finds a Present row without a time",
                             has(issues, "Present row has no time")))

        store.file_for("2026-11-27").write_text("a,b\n1,2\n", encoding="utf-8")
        results.append(check("Verify finds wrong column headings",
                             has(reports.verify_day("2026-11-27"), "column headings")))
        results.append(check("Verify reports a missing file",
                             has(reports.verify_day("2026-12-02"), "No attendance file")))

    print()
    if all(results):
        print("Attendance reports are working.")
        return 0
    print("Some checks failed. Fix the FAIL lines above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())