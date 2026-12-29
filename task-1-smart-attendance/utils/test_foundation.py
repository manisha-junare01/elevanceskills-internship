"""
test_foundation.py
Checks settings, folders, logging and the attendance-window logic.
Run from the project root:
    python -m utils.test_foundation
"""

import copy
from datetime import datetime

from config.settings import (
    ensure_directories,
    load_settings,
    resolve_path,
    validate_settings,
)
from utils.helpers import CLOSED, NOT_STARTED, OPEN, get_window_status
from utils.logger import get_logger, setup_logging


def check(label: str, condition: bool) -> bool:
    print(f"[{'PASS' if condition else 'FAIL'}] {label}")
    return condition


def raises_value_error(settings: dict) -> bool:
    try:
        validate_settings(settings)
    except ValueError:
        return True
    return False


def main() -> int:
    results = []

    # 1. Settings and folders
    settings = load_settings()
    window = settings["attendance_window"]
    results.append(check("settings.json loaded", "start_time" in window))
    ensure_directories(settings)
    results.append(
        check(
            "Project folders exist",
            resolve_path(settings, "attendance_dir").is_dir()
            and resolve_path(settings, "student_dataset").is_dir(),
        )
    )

    # 2. Logging
    setup_logging()
    get_logger("test_foundation").info("Foundation test log line")
    log_file = resolve_path(settings, "log_file")
    results.append(
        check(
            "Log file written",
            log_file.exists()
            and "Foundation test log line" in log_file.read_text("utf-8"),
        )
    )

    # 3. Window status (uses the start/end from settings.json; the
    #    expected results below assume the default 09:30-10:00)
    day = (2026, 11, 21)
    if (window["start_time"], window["end_time"]) == ("09:30", "10:00"):
        cases = [
            ((9, 0, 0), NOT_STARTED),
            ((9, 29, 59), NOT_STARTED),
            ((9, 30, 0), OPEN),
            ((9, 59, 59), OPEN),
            ((10, 0, 0), CLOSED),
            ((11, 0, 0), CLOSED),
        ]
        for (h, m, s), expected in cases:
            status = get_window_status(
                window["start_time"],
                window["end_time"],
                datetime(*day, h, m, s),
            )
            results.append(
                check(f"{h:02d}:{m:02d}:{s:02d} -> {expected}", status == expected)
            )
    else:
        print("[SKIP] Window tests skipped: times are not the 09:30-10:00 default")

    # 4. Validation rejects bad values
    bad_order = copy.deepcopy(settings)
    bad_order["attendance_window"]["end_time"] = "09:00"
    results.append(check("End before start rejected", raises_value_error(bad_order)))

    bad_format = copy.deepcopy(settings)
    bad_format["attendance_window"]["start_time"] = "25:99"
    results.append(check("Invalid time '25:99' rejected", raises_value_error(bad_format)))

    print()
    if all(results):
        print("Phase 3 foundation is working.")
        return 0
    print("Some checks failed. Fix the FAIL lines above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())