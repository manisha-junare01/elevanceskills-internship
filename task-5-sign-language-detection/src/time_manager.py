from datetime import datetime

from utils import load_config


def _window():
    access = load_config()["access"]
    return tuple(datetime.strptime(str(access[key]), "%H:%M").time()
                 for key in ("start_time", "end_time"))


def is_allowed(now=None):
    """Start is included, end is excluded. Windows that cross midnight also work."""
    start, end = _window()
    current = (now or datetime.now()).time()
    if start <= end:
        return start <= current < end
    return current >= start or current < end


def message():
    start, end = (t.strftime("%I:%M %p").lstrip("0") for t in _window())
    return f"Sign Language Detection is available only between {start} and {end}."
