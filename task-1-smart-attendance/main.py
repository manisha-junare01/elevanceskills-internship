"""
main.py
Starts the Smart Attendance application.

Run from the project root:
    python main.py
"""

import logging
import sys
import tkinter as tk
from tkinter import messagebox

from utils.logger import setup_logging


def enable_sharp_text() -> None:
    """Stop Windows from blurring the window on high-DPI screens."""
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # noqa: BLE001 - purely cosmetic
        pass


def main() -> int:
    setup_logging()
    logger = logging.getLogger("main")
    enable_sharp_text()

    try:
        from gui.app_context import AppContext
        from gui.main_window import MainWindow
        context = AppContext()
        app = MainWindow(context)
    except Exception as error:  # noqa: BLE001
        logger.exception("The application could not start")
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(
            "Startup error",
            f"The application could not start:\n\n{error}\n\n"
            "Details are in logs/app.log.")
        root.destroy()
        return 1

    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())