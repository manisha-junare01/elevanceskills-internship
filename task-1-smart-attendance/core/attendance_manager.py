"""
attendance_manager.py
All attendance rules: time window, duplicate prevention, unknown faces,
confirmation over several frames, and Absent calculation.

It does not touch the camera or models. It receives recognition results
and decides what to record. The clock can be passed in (the `now`
arguments), which makes every rule testable.
"""

import logging
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

from core.csv_store import AttendanceStorageError, AttendanceStore
from core.student_registry import StudentRegistry
from utils.helpers import (
    CLOSED,
    NOT_STARTED,
    get_window_status,
    time_str,
    today_str,
)

logger = logging.getLogger(__name__)

# Outcomes of process_recognition()
MARKED = "MARKED"
CONFIRMING = "CONFIRMING"
ALREADY_MARKED = "ALREADY_MARKED"
UNKNOWN_FACE = "UNKNOWN_FACE"
UNKNOWN_STUDENT = "UNKNOWN_STUDENT"
WINDOW_NOT_STARTED = "WINDOW_NOT_STARTED"
WINDOW_CLOSED = "WINDOW_CLOSED"
SESSION_NOT_ACTIVE = "SESSION_NOT_ACTIVE"
STORAGE_ERROR = "STORAGE_ERROR"

# The same student must be recognised in this many consecutive frames
# (each less than STREAK_TIMEOUT_SECONDS apart) before attendance is marked.
CONFIRMATION_FRAMES = 5
STREAK_TIMEOUT_SECONDS = 2.0


class AttendanceError(Exception):
    """An attendance action was not allowed (wrong time, no students...)."""


@dataclass
class MarkResult:
    outcome: str
    message: str
    student_id: Optional[str] = None
    name: Optional[str] = None


class AttendanceManager:
    def __init__(
        self,
        settings: dict,
        registry: StudentRegistry,
        store: AttendanceStore,
        confirmation_frames: int = CONFIRMATION_FRAMES,
        streak_timeout: float = STREAK_TIMEOUT_SECONDS,
    ) -> None:
        self.registry = registry
        self.store = store
        self.confirmation_frames = confirmation_frames
        self.streak_timeout = streak_timeout

        self.session_active = False       # marking allowed (Start pressed)
        self._session_started = False     # Start was pressed today
        self._finalized = False
        self._day: Optional[str] = None
        self._status_by_id: Dict[str, str] = {}   # student_id -> Present/Absent
        self._students: Dict[str, Dict[str, str]] = {}
        self._streaks: Dict[str, dict] = {}

        self.reload_settings(settings)
        self.refresh_students()

    # ---------- settings and state ----------
    def reload_settings(self, settings: dict) -> None:
        window = settings["attendance_window"]
        self._start_time = window["start_time"]
        self._end_time = window["end_time"]

    def refresh_students(self) -> None:
        """Re-read the registered students (after registering new ones)."""
        self._students = {s["student_id"]: s
                          for s in self.registry.list_students()}

    def window_status(self, now: Optional[datetime] = None) -> str:
        return get_window_status(self._start_time, self._end_time,
                                 now or datetime.now())

    def _ensure_day(self, now: datetime) -> None:
        """Load today's records; start fresh state when the date changes."""
        day = today_str(now)
        if day == self._day:
            return
        rows = self.store.read(day)          # may raise AttendanceStorageError
        self._status_by_id = {r["Student_ID"]: r["Status"] for r in rows}
        self._finalized = "Absent" in self._status_by_id.values()
        self._day = day
        self.session_active = False
        self._session_started = False
        self._streaks.clear()

    # ---------- session control ----------
    def start_session(self, now: Optional[datetime] = None) -> str:
        """
        Allow marking. Returns the window status: NOT_STARTED (waiting),
        OPEN, or CLOSED (marking is not possible, session stays inactive).
        """
        now = now or datetime.now()
        self._ensure_day(now)
        self.refresh_students()
        if not self._students:
            raise AttendanceError("No students are registered yet.")
        status = self.window_status(now)
        if status == CLOSED:
            self.session_active = False
            return status
        self.session_active = True
        self._session_started = True
        self._streaks.clear()
        return status

    def stop_session(self) -> None:
        """Pause marking. Absent is still calculated after the window closes."""
        self.session_active = False
        self._streaks.clear()

    # ---------- marking ----------
    def process_recognition(
        self,
        student_id: Optional[str],
        emotion: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> MarkResult:
        """Handle one recognised face (student_id None = Unknown face)."""
        now = now or datetime.now()
        try:
            self._ensure_day(now)
        except AttendanceStorageError as error:
            return MarkResult(STORAGE_ERROR, str(error))

        if student_id is None:
            return MarkResult(UNKNOWN_FACE, "Unknown face - not marked")

        status = self.window_status(now)
        if status == NOT_STARTED:
            return MarkResult(WINDOW_NOT_STARTED,
                              f"Attendance has not started (opens {self._start_time})")
        if status == CLOSED:
            return MarkResult(WINDOW_CLOSED,
                              f"Attendance is closed (closed {self._end_time})")
        if not self.session_active:
            return MarkResult(SESSION_NOT_ACTIVE,
                              "Attendance session is not active")

        student = self._students.get(student_id)
        if student is None:
            return MarkResult(UNKNOWN_STUDENT,
                              f"{student_id} is not a registered student")
        name = student["name"]

        if student_id in self._status_by_id:
            return MarkResult(ALREADY_MARKED,
                              f"{name} is already recorded today "
                              f"({self._status_by_id[student_id]})",
                              student_id, name)

        # Confirmation: the same student in several consecutive frames
        streak = self._streaks.get(student_id)
        if (streak is None
                or (now - streak["last"]).total_seconds() > self.streak_timeout):
            streak = {"count": 0, "last": now, "emotions": []}
        streak["count"] += 1
        streak["last"] = now
        if emotion:
            streak["emotions"].append(emotion)
        self._streaks[student_id] = streak

        if streak["count"] < self.confirmation_frames:
            return MarkResult(
                CONFIRMING,
                f"Confirming {name} ({streak['count']}/{self.confirmation_frames})",
                student_id, name)
        return self._mark_present(student_id, name, streak, now)

    def _mark_present(self, student_id, name, streak, now) -> MarkResult:
        emotions = streak["emotions"]
        emotion = Counter(emotions).most_common(1)[0][0] if emotions else ""
        row = {
            "Student_ID": student_id,
            "Name": name,
            "Date": today_str(now),
            "Time": time_str(now),
            "Status": "Present",
            "Emotion": emotion,
        }
        try:
            self.store.append(self._day, [row])
        except AttendanceStorageError as error:
            # Not marked. The streak is kept, so the next frame retries.
            logger.error("Could not save attendance for %s: %s", student_id, error)
            return MarkResult(STORAGE_ERROR, str(error), student_id, name)
        self._status_by_id[student_id] = "Present"
        self._streaks.pop(student_id, None)
        logger.info("Marked %s (%s) Present at %s", name, student_id, row["Time"])
        return MarkResult(MARKED, f"{name} marked Present at {row['Time']}",
                          student_id, name)

    # ---------- absent calculation ----------
    def tick(self, now: Optional[datetime] = None) -> Optional[List[dict]]:
        """
        Call regularly while the app runs. When a session was started today
        and the window has now closed, finalize once and return the Absent
        rows (possibly an empty list). Returns None when nothing happened.
        """
        now = now or datetime.now()
        try:
            self._ensure_day(now)
        except AttendanceStorageError as error:
            logger.error("tick failed: %s", error)
            return None
        if (self._session_started and not self._finalized
                and self.window_status(now) == CLOSED):
            return self.finalize_session(now)
        return None

    def finalize_session(self, now: Optional[datetime] = None) -> List[dict]:
        """
        Mark every registered student with no record today as Absent.
        Only allowed after the window has ended. Safe to call twice.
        """
        now = now or datetime.now()
        self._ensure_day(now)
        if self.window_status(now) != CLOSED:
            raise AttendanceError(
                "Absent students can only be calculated after the attendance "
                f"window ends at {self._end_time}.")
        self.refresh_students()
        rows = [
            {"Student_ID": sid, "Name": s["name"], "Date": self._day,
             "Time": "", "Status": "Absent", "Emotion": ""}
            for sid, s in self._students.items()
            if sid not in self._status_by_id
        ]
        self.store.append(self._day, rows)       # raises on storage error
        for row in rows:
            self._status_by_id[row["Student_ID"]] = "Absent"
        self._finalized = True
        self.session_active = False
        self._streaks.clear()
        logger.info("Session finalized: %d absent", len(rows))
        return rows

    # ---------- information for the GUI ----------
    def pending_students(self, now: Optional[datetime] = None) -> List[dict]:
        """Registered students with no record yet (NOT the same as Absent)."""
        self._ensure_day(now or datetime.now())
        return [s for sid, s in self._students.items()
                if sid not in self._status_by_id]

    def get_records(self, now: Optional[datetime] = None) -> List[dict]:
        now = now or datetime.now()
        self._ensure_day(now)
        return self.store.read(self._day)

    def get_summary(self, now: Optional[datetime] = None) -> dict:
        now = now or datetime.now()
        self._ensure_day(now)
        statuses = list(self._status_by_id.values())
        present = statuses.count("Present")
        absent = statuses.count("Absent")
        return {
            "date": self._day,
            "window_status": self.window_status(now),
            "total_registered": len(self._students),
            "present": present,
            "absent": absent,
            "pending": len(self._students) - present - absent,
            "session_active": self.session_active,
            "finalized": self._finalized,
        }