"""
helpers.py
Small shared functions: time parsing and the attendance-window check.
This file must not import anything from config/ (to avoid circular imports).
"""

from datetime import datetime, time
from typing import Optional, Union

TIME_FORMAT = "%H:%M"

# The three states of the attendance window
NOT_STARTED = "NOT_STARTED"
OPEN = "OPEN"
CLOSED = "CLOSED"


def parse_hhmm(text: str) -> time:
    """Convert 'HH:MM' (24-hour) text to a time object."""
    try:
        return datetime.strptime(text.strip(), TIME_FORMAT).time()
    except (ValueError, AttributeError) as error:
        raise ValueError(
            f"'{text}' is not a valid time. Use 24-hour HH:MM, e.g. 09:30."
        ) from error


def today_str(now: Optional[datetime] = None) -> str:
    """Date as YYYY-MM-DD (used in file names and records)."""
    return (now or datetime.now()).strftime("%Y-%m-%d")


def time_str(now: Optional[datetime] = None) -> str:
    """Time as HH:MM:SS (the exact time a student was identified)."""
    return (now or datetime.now()).strftime("%H:%M:%S")


def get_window_status(
    start_time: Union[str, time],
    end_time: Union[str, time],
    now: Optional[datetime] = None,
) -> str:
    """
    Return NOT_STARTED, OPEN or CLOSED.
    The window includes the start time and excludes the end time,
    so with 09:30-10:00, 09:30:00 is OPEN and 10:00:00 is CLOSED.
    """
    start = parse_hhmm(start_time) if isinstance(start_time, str) else start_time
    end = parse_hhmm(end_time) if isinstance(end_time, str) else end_time
    current = (now or datetime.now()).time()

    if current < start:
        return NOT_STARTED
    if current < end:
        return OPEN
    return CLOSED