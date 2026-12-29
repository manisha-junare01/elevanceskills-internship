"""
csv_store.py
Reads and writes the daily attendance CSV (attendance_YYYY-MM-DD.csv).

The file is saved as UTF-8 with a BOM ("utf-8-sig") so Excel opens it
correctly, including names with non-English letters.
Excel export and the GUI table come in Phase 8/9.
"""

import csv
import logging
from pathlib import Path
from typing import Dict, List

from config.settings import resolve_path

logger = logging.getLogger(__name__)

COLUMNS = ["Student_ID", "Name", "Date", "Time", "Status", "Emotion"]
ENCODING = "utf-8-sig"


class AttendanceStorageError(Exception):
    """The attendance file could not be read or written."""


class AttendanceStore:
    def __init__(self, settings: dict) -> None:
        self.directory: Path = resolve_path(settings, "attendance_dir")

    def file_for(self, date_text: str) -> Path:
        return self.directory / f"attendance_{date_text}.csv"

    def read(self, date_text: str) -> List[Dict[str, str]]:
        """All rows for a date (empty list if there is no file yet)."""
        path = self.file_for(date_text)
        if not path.exists():
            return []
        try:
            with open(path, "r", newline="", encoding=ENCODING) as file:
                return list(csv.DictReader(file))
        except OSError as error:
            raise AttendanceStorageError(
                f"Could not read {path.name}: {error}") from error

    def append(self, date_text: str, rows: List[Dict[str, str]]) -> None:
        """Add rows to the day's file (the header is written once)."""
        if not rows:
            return
        path = self.file_for(date_text)
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            needs_header = not path.exists() or path.stat().st_size == 0
            with open(path, "a", newline="", encoding=ENCODING) as file:
                writer = csv.DictWriter(file, fieldnames=COLUMNS)
                if needs_header:
                    writer.writeheader()
                writer.writerows(rows)
        except PermissionError as error:
            raise AttendanceStorageError(
                f"Cannot write {path.name}. If it is open in Excel, "
                "close it and try again.") from error
        except OSError as error:
            raise AttendanceStorageError(
                f"Could not write {path.name}: {error}") from error
        logger.info("Wrote %d row(s) to %s", len(rows), path.name)