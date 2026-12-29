"""
attendance_tools.py
Terminal tool to list, show, verify, export and open attendance records.

Run from the project root:
    python -m utils.attendance_tools list
    python -m utils.attendance_tools show [DATE]
    python -m utils.attendance_tools verify [DATE]
    python -m utils.attendance_tools export [DATE]
    python -m utils.attendance_tools export-all
    python -m utils.attendance_tools open [DATE]
    python -m utils.attendance_tools open-folder
DATE is YYYY-MM-DD and defaults to today.
"""

import argparse

from config.settings import ensure_directories, load_settings
from core.attendance_reports import AttendanceReports, open_with_default_app
from core.csv_store import COLUMNS, AttendanceStorageError, AttendanceStore
from core.student_registry import StudentRegistry
from utils.helpers import today_str
from utils.logger import setup_logging

ACTIONS = ["list", "show", "verify", "export", "export-all", "open",
           "open-folder"]


def print_table(rows) -> None:
    if not rows:
        print("No records.")
        return
    widths = {c: max(len(c), *(len(r.get(c) or "") for r in rows))
              for c in COLUMNS}
    print("  ".join(c.ljust(widths[c]) for c in COLUMNS))
    print("  ".join("-" * widths[c] for c in COLUMNS))
    for row in rows:
        print("  ".join((row.get(c) or "").ljust(widths[c]) for c in COLUMNS))


def main() -> int:
    parser = argparse.ArgumentParser(description="Attendance record tools.")
    parser.add_argument("action", choices=ACTIONS)
    parser.add_argument("date", nargs="?", help="YYYY-MM-DD (default: today)")
    args = parser.parse_args()

    setup_logging()
    settings = load_settings()
    ensure_directories(settings)
    store = AttendanceStore(settings)
    reports = AttendanceReports(settings, store, StudentRegistry(settings))
    date_text = args.date or today_str()

    try:
        if args.action == "list":
            dates = reports.available_dates()
            if not dates:
                print("No attendance files yet.")
            for day in dates:
                s = reports.day_summary(day)
                print(f"{day}   Present {s['present']}   Absent {s['absent']}")
        elif args.action == "show":
            print(f"Attendance for {date_text} ({store.file_for(date_text)})\n")
            print_table(store.read(date_text))
        elif args.action == "verify":
            issues = reports.verify_day(date_text)
            if not issues:
                print(f"{date_text}: no problems found.")
            else:
                print(f"{date_text}: {len(issues)} problem(s) found:")
                for issue in issues:
                    print(f"  - {issue}")
                return 1
        elif args.action == "export":
            print(f"Exported to {reports.export_excel(date_text)}")
        elif args.action == "export-all":
            print(f"Exported to {reports.export_all_excel()}")
        elif args.action == "open":
            path = store.file_for(date_text)
            open_with_default_app(path)
            print(f"Opened {path}")
        elif args.action == "open-folder":
            open_with_default_app(store.directory)
            print(f"Opened {store.directory}")
    except (ValueError, AttendanceStorageError, FileNotFoundError, OSError) as error:
        print(f"ERROR: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())