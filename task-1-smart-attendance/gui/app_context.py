"""
app_context.py
Creates the shared objects once. Every tab uses the same context.
Passing `settings` is only used by tests; the app loads settings.json.
"""

from config.settings import ensure_directories, load_settings
from core.attendance_manager import AttendanceManager
from core.attendance_reports import AttendanceReports
from core.csv_store import AttendanceStore
from core.session_controller import SynchronizedManager
from core.student_registry import StudentRegistry


class AppContext:
    def __init__(self, settings: dict = None) -> None:
        self.settings = settings if settings is not None else load_settings()
        ensure_directories(self.settings)
        self.registry = StudentRegistry(self.settings)
        self.store = AttendanceStore(self.settings)
        self.reports = AttendanceReports(self.settings, self.store, self.registry)
        self.manager = SynchronizedManager(
            AttendanceManager(self.settings, self.registry, self.store))