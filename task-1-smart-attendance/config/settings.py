"""
settings.py
Loads, validates and saves the project settings (config/settings.json).
All paths in the settings file are relative to the project root, so the
project works from any folder or drive.
"""

import copy
import json
import logging
from pathlib import Path

from utils.helpers import parse_hhmm

logger = logging.getLogger(__name__)

# Project root = the folder that contains main.py (one level above config/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SETTINGS_FILE = PROJECT_ROOT / "config" / "settings.json"

# Used when settings.json is missing or has missing keys
DEFAULT_SETTINGS = {
    "attendance_window": {"start_time": "09:30", "end_time": "10:00"},
    "camera_index": 0,
    "face_detection": {
        "scale_factor": 1.2,
        "min_neighbors": 5,
        "min_face_size": 80,
    },
    "face_recognition": {
        "image_size": 200,
        "images_per_student": 50,
        "confidence_threshold": 70.0,
        "test_split": 0.2,
    },
    "emotion": {"enabled": True, "image_size": 48},
    "paths": {
        "student_dataset": "dataset/students",
        "emotion_dataset": "dataset/emotions",
        "student_list": "dataset/students.csv",
        "face_model": "models/face_lbph.yml",
        "label_map": "models/face_labels.json",
        "emotion_model": "models/emotion_cnn.keras",
        "attendance_dir": "attendance_records",
        "reports_dir": "reports",
        "log_file": "logs/app.log",
    },
}

# Paths that are folders (the others are files)
_DIRECTORY_KEYS = (
    "student_dataset",
    "emotion_dataset",
    "attendance_dir",
    "reports_dir",
)


def _deep_merge(base: dict, override: dict) -> dict:
    """Return base updated with override, merging nested dictionaries."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def validate_settings(settings: dict) -> None:
    """Raise ValueError with a clear message if any setting is invalid."""
    window = settings["attendance_window"]
    try:
        start = parse_hhmm(window["start_time"])
        end = parse_hhmm(window["end_time"])
    except ValueError as error:
        raise ValueError(f"Invalid attendance time: {error}") from error
    if end <= start:
        raise ValueError("End time must be later than start time.")

    camera_index = settings["camera_index"]
    if not isinstance(camera_index, int) or camera_index < 0:
        raise ValueError("camera_index must be a whole number (0 or more).")

    recognition = settings["face_recognition"]
    if recognition["confidence_threshold"] <= 0:
        raise ValueError("confidence_threshold must be greater than 0.")
    if not 0 < recognition["test_split"] < 1:
        raise ValueError("test_split must be between 0 and 1.")
    if recognition["images_per_student"] < 1:
        raise ValueError("images_per_student must be at least 1.")


def save_settings(settings: dict) -> None:
    """Validate and write settings to settings.json."""
    validate_settings(settings)
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SETTINGS_FILE, "w", encoding="utf-8") as file:
        json.dump(settings, file, indent=2)
    logger.info("Settings saved to %s", SETTINGS_FILE)


def load_settings() -> dict:
    """
    Load settings.json, filling any missing keys with defaults.
    If the file does not exist, create it with the defaults.
    Raises ValueError if the file is damaged or contains invalid values.
    """
    if not SETTINGS_FILE.exists():
        settings = copy.deepcopy(DEFAULT_SETTINGS)
        save_settings(settings)
        return settings

    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as file:
            user_settings = json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"settings.json is not valid JSON: {error}"
        ) from error

    settings = _deep_merge(DEFAULT_SETTINGS, user_settings)
    validate_settings(settings)
    return settings


def resolve_path(settings: dict, key: str) -> Path:
    """Turn a relative path from the settings into an absolute Path."""
    return PROJECT_ROOT / settings["paths"][key]


def ensure_directories(settings: dict) -> None:
    """Create all project folders if they do not exist."""
    for key in _DIRECTORY_KEYS:
        resolve_path(settings, key).mkdir(parents=True, exist_ok=True)
    resolve_path(settings, "log_file").parent.mkdir(
        parents=True, exist_ok=True
    )
    resolve_path(settings, "face_model").parent.mkdir(
        parents=True, exist_ok=True
    )