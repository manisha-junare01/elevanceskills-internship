"""
test_attendance_manager.py
Tests every attendance rule with a fake clock and a temporary folder.

Run from the project root:
    python -m utils.test_attendance_manager
"""

import copy
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

from config.settings import load_settings
from core.attendance_manager import (
    ALREADY_MARKED,
    CONFIRMING,
    MARKED,
    STORAGE_ERROR,
    UNKNOWN_FACE,
    UNKNOWN_STUDENT,
    WINDOW_CLOSED,
    WINDOW_NOT_STARTED,
    AttendanceError,
    AttendanceManager,
)
from core.csv_store import COLUMNS, AttendanceStorageError, AttendanceStore
from core.student_registry import StudentRegistry
from utils.helpers import NOT_STARTED


def check(label: str, condition: bool) -> bool:
    print(f"[{'PASS' if condition else 'FAIL'}] {label}")
    return bool(condition)


def at(day: int, hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(2026, 11, day, hour, minute, second)


def sightings(manager, student_id, emotions, start):
    """Feed one recognition every 0.2 s. Returns the last result."""
    result = None
    for i, emotion in enumerate(emotions):
        result = manager.process_recognition(
            student_id, emotion, start + timedelta(seconds=0.2 * i))
    return result


def make_environment(temp: str, student_names):
    settings = copy.deepcopy(load_settings())
    settings["paths"]["student_dataset"] = str(Path(temp) / "students")
    settings["paths"]["student_list"] = str(Path(temp) / "students.csv")
    settings["paths"]["attendance_dir"] = str(Path(temp) / "attendance")
    settings["attendance_window"] = {"start_time": "09:30", "end_time": "10:00"}
    registry = StudentRegistry(settings)
    for name in student_names:
        registry.add_student(name, consent_given=True)
    return settings, registry, AttendanceStore(settings)


def main() -> int:
    results = []
    names = ["Test Student One", "Test Student Two", "Test Student Three"]

    with tempfile.TemporaryDirectory() as temp:
        settings, registry, store = make_environment(temp, names)
        manager = AttendanceManager(settings, registry, store)

        # ---- before the window ----
        status = manager.start_session(at(23, 9, 0))
        results.append(check("Before 09:30: window status is NOT_STARTED",
                             status == NOT_STARTED))
        early = manager.process_recognition("Student_001", "happy", at(23, 9, 0))
        results.append(check("Before 09:30: attendance refused",
                             early.outcome == WINDOW_NOT_STARTED
                             and not store.file_for("2026-11-23").exists()))

        # ---- during the window ----
        last = sightings(manager, "Student_001",
                         ["happy", "happy", "neutral", "happy"], at(23, 9, 31))
        results.append(check("Needs 5 frames: 4 sightings only CONFIRMING",
                             last.outcome == CONFIRMING
                             and not store.read("2026-11-23")))
        fifth = manager.process_recognition("Student_001", "happy",
                                            at(23, 9, 31, 1))
        rows = store.read("2026-11-23")
        results.append(check("5th consecutive sighting marks Present",
                             fifth.outcome == MARKED and len(rows) == 1
                             and rows[0]["Status"] == "Present"
                             and rows[0]["Date"] == "2026-11-23"
                             and rows[0]["Time"].startswith("09:31")))
        results.append(check("Emotion saved is the most common one (happy)",
                             rows[0]["Emotion"] == "happy"))

        # ---- duplicates, unknown faces ----
        again = sightings(manager, "Student_001", ["sad"] * 6, at(23, 9, 32))
        results.append(check("Duplicate attendance prevented",
                             again.outcome == ALREADY_MARKED
                             and len(store.read("2026-11-23")) == 1))
        results.append(check("Unknown face (None) never marked",
                             manager.process_recognition(None, "happy", at(23, 9, 33)).outcome
                             == UNKNOWN_FACE))
        results.append(check("Unregistered ID never marked",
                             manager.process_recognition("Student_999", "happy", at(23, 9, 33)).outcome
                             == UNKNOWN_STUDENT))

        # ---- streak resets after a gap ----
        sightings(manager, "Student_002", ["sad"] * 3, at(23, 9, 35, 0))
        gap = sightings(manager, "Student_002", ["sad"] * 3, at(23, 9, 35, 30))
        results.append(check("A gap over 2 s restarts the count (not marked)",
                             gap.outcome == CONFIRMING))
        done = sightings(manager, "Student_002", ["sad"] * 2, at(23, 9, 35, 31))
        results.append(check("Consecutive sightings after the gap mark Present",
                             done.outcome == MARKED))

        # ---- Absent not allowed before the end ----
        try:
            manager.finalize_session(at(23, 9, 50))
            blocked = False
        except AttendanceError:
            blocked = True
        results.append(check("Absent cannot be calculated before 10:00", blocked))
        results.append(check("tick() before 10:00 does nothing",
                             manager.tick(at(23, 9, 59, 59)) is None))

        # ---- after the window ----
        late = manager.process_recognition("Student_003", "sad", at(23, 10, 0, 1))
        results.append(check("After 10:00: attendance refused",
                             late.outcome == WINDOW_CLOSED
                             and len(store.read("2026-11-23")) == 2))
        absent_rows = manager.tick(at(23, 10, 0, 1))
        rows = store.read("2026-11-23")
        statuses = {r["Student_ID"]: r["Status"] for r in rows}
        results.append(check("Window closes: absent students marked automatically",
                             absent_rows is not None and len(absent_rows) == 1
                             and statuses == {"Student_001": "Present",
                                              "Student_002": "Present",
                                              "Student_003": "Absent"}))
        results.append(check("Finalizing twice adds no extra rows",
                             manager.tick(at(23, 10, 5)) is None
                             and len(store.read("2026-11-23")) == 3))
        summary = manager.get_summary(at(23, 10, 5))
        results.append(check("Summary: 2 present, 1 absent, 0 pending",
                             (summary["present"], summary["absent"],
                              summary["pending"]) == (2, 1, 0)
                             and summary["finalized"]))

        # ---- CSV format ----
        path = store.file_for("2026-11-23")
        results.append(check("CSV is UTF-8 with BOM (opens correctly in Excel)",
                             path.read_bytes().startswith(b"\xef\xbb\xbf")))
        header = path.read_text(encoding="utf-8-sig").splitlines()[0]
        results.append(check("CSV has the expected column headings",
                             header == ",".join(COLUMNS)))

        # ---- restart during the window ----
        first = AttendanceManager(settings, registry, store)
        first.start_session(at(24, 9, 31))
        sightings(first, "Student_001", ["happy"] * 5, at(24, 9, 31))
        second = AttendanceManager(settings, registry, store)   # "restart"
        second.start_session(at(24, 9, 40))
        again = second.process_recognition("Student_001", "happy", at(24, 9, 40))
        results.append(check("After restart: already-marked student not duplicated",
                             again.outcome == ALREADY_MARKED
                             and second.get_summary(at(24, 9, 40))["present"] == 1
                             and len(store.read("2026-11-24")) == 1))

        # ---- app opened after the window ----
        late_app = AttendanceManager(settings, registry, store)
        status = late_app.start_session(at(25, 10, 30))
        results.append(check("Opened after 10:00: session does not start",
                             status == "CLOSED" and not late_app.session_active))
        results.append(check("Opened after 10:00: nothing is finalized automatically",
                             late_app.tick(at(25, 10, 30)) is None
                             and not store.file_for("2026-11-25").exists()))
        results.append(check("Opened after 10:00: marking says window closed",
                             late_app.process_recognition("Student_001", "happy", at(25, 10, 30)).outcome
                             == WINDOW_CLOSED))
        explicit = late_app.finalize_session(at(25, 10, 30))
        results.append(check("Explicit finalize marks all 3 students Absent",
                             len(explicit) == 3
                             and all(r["Status"] == "Absent"
                                     for r in store.read("2026-11-25"))))

        # ---- storage failure (e.g. file open in Excel) ----
        flaky = AttendanceManager(settings, registry, store)
        flaky.start_session(at(26, 9, 30))
        original_append = store.append

        def locked(*args, **kwargs):
            raise AttendanceStorageError("file is locked")

        store.append = locked
        failed = sightings(flaky, "Student_001", ["happy"] * 5, at(26, 9, 31))
        results.append(check("File locked: STORAGE_ERROR and student NOT marked",
                             failed.outcome == STORAGE_ERROR
                             and flaky.get_summary(at(26, 9, 31, 1))["present"] == 0))
        store.append = original_append
        retry = flaky.process_recognition("Student_001", "happy", at(26, 9, 31, 1))
        results.append(check("After the file is free, the next frame saves it",
                             retry.outcome == MARKED
                             and len(store.read("2026-11-26")) == 1))

        # ---- configurable time window ----
        changed = copy.deepcopy(settings)
        changed["attendance_window"] = {"start_time": "10:00", "end_time": "10:30"}
        flaky.reload_settings(changed)
        results.append(check("Changed time window takes effect",
                             flaky.window_status(at(26, 9, 45)) == NOT_STARTED))

    # ---- no students ----
    with tempfile.TemporaryDirectory() as empty_temp:
        settings, registry, store = make_environment(empty_temp, [])
        empty = AttendanceManager(settings, registry, store)
        try:
            empty.start_session(at(23, 9, 31))
            refused = False
        except AttendanceError:
            refused = True
        results.append(check("Cannot start with no registered students", refused))

    print()
    if all(results):
        print("Attendance manager is working.")
        return 0
    print("Some checks failed. Fix the FAIL lines above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())