"""
logger.py
Sets up logging once for the whole project: messages go to the
console and to logs/app.log (the log file rotates when it gets large).
"""

import logging
from logging.handlers import RotatingFileHandler

from config.settings import PROJECT_ROOT, load_settings, resolve_path

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_configured = False


def setup_logging(level: int = logging.INFO) -> None:
    """Configure logging. Safe to call more than once."""
    global _configured
    if _configured:
        return

    # If settings are broken we still want a log file, so fall back.
    try:
        log_file = resolve_path(load_settings(), "log_file")
    except Exception:  # noqa: BLE001
        log_file = PROJECT_ROOT / "logs" / "app.log"

    log_file.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(_LOG_FORMAT)

    file_handler = RotatingFileHandler(
        log_file, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(level)
    root.addHandler(file_handler)
    root.addHandler(console_handler)
    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Get a named logger (call setup_logging() once at startup)."""
    return logging.getLogger(name)