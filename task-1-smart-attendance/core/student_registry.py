"""
student_registry.py
Keeps the list of registered students (dataset/students.csv) and the
student image folders (dataset/students/Student_001/ ...).

students.csv columns: student_id, name, registered_on, consent_given
"""

import csv
import logging
import re
from pathlib import Path
from typing import Dict, List

from config.settings import resolve_path
from utils.helpers import today_str

logger = logging.getLogger(__name__)

FIELDS = ["student_id", "name", "registered_on", "consent_given"]
_ID_PATTERN = re.compile(r"Student_(\d+)")


def validate_name(name: str) -> str:
    """Return the cleaned name or raise ValueError."""
    cleaned = " ".join(name.split())
    if not 2 <= len(cleaned) <= 50:
        raise ValueError("Name must be 2 to 50 characters long.")
    if not cleaned[0].isalpha() or not all(
        ch.isalpha() or ch in " .'-" for ch in cleaned
    ):
        raise ValueError(
            "Name may contain only letters, spaces and . ' - characters."
        )
    return cleaned


class StudentRegistry:
    def __init__(self, settings: dict) -> None:
        self.csv_path: Path = resolve_path(settings, "student_list")
        self.dataset_dir: Path = resolve_path(settings, "student_dataset")

    # ---------- reading ----------
    def list_students(self) -> List[Dict[str, str]]:
        if not self.csv_path.exists():
            return []
        with open(self.csv_path, "r", newline="", encoding="utf-8") as file:
            return list(csv.DictReader(file))

    def get_student(self, student_id: str) -> Dict[str, str]:
        for student in self.list_students():
            if student["student_id"] == student_id:
                return student
        raise KeyError(f"Student '{student_id}' is not registered.")

    def student_folder(self, student_id: str) -> Path:
        return self.dataset_dir / student_id

    def image_count(self, student_id: str) -> int:
        folder = self.student_folder(student_id)
        return len(list(folder.glob("*.jpg"))) if folder.exists() else 0

    def next_student_id(self) -> str:
        """Next free ID, looking at both the CSV and existing folders."""
        known = [s["student_id"] for s in self.list_students()]
        if self.dataset_dir.exists():
            known += [p.name for p in self.dataset_dir.iterdir() if p.is_dir()]
        numbers = [0]
        for student_id in known:
            match = _ID_PATTERN.fullmatch(student_id)
            if match:
                numbers.append(int(match.group(1)))
        return f"Student_{max(numbers) + 1:03d}"

    # ---------- writing ----------
    def _write_all(self, rows: List[Dict[str, str]]) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.csv_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    def add_student(self, name: str, consent_given: bool) -> Dict[str, str]:
        """Register a student and create their (empty) image folder."""
        if not consent_given:
            raise ValueError("Consent is required to register a student.")
        cleaned = validate_name(name)

        rows = self.list_students()
        if any(r["name"].lower() == cleaned.lower() for r in rows):
            raise ValueError(f"'{cleaned}' is already registered.")

        student = {
            "student_id": self.next_student_id(),
            "name": cleaned,
            "registered_on": today_str(),
            "consent_given": "yes",
        }
        self.student_folder(student["student_id"]).mkdir(
            parents=True, exist_ok=True
        )
        rows.append(student)
        self._write_all(rows)
        logger.info("Registered %s (%s)", cleaned, student["student_id"])
        return student

    def rollback_student(self, student_id: str) -> None:
        """Undo a registration that captured no images (empty folder only)."""
        rows = [r for r in self.list_students() if r["student_id"] != student_id]
        self._write_all(rows)
        try:
            self.student_folder(student_id).rmdir()  # only works if empty
        except OSError:
            pass
        logger.info("Rolled back registration of %s", student_id)
        