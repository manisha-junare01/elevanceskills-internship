"""
test_gui_smoke.py
Builds the real window with temporary data and exercises the tabs.
Dialogs are replaced by recorders, so nothing pops up and nothing blocks.
Needs a display (your normal Windows desktop is fine).

Run from the project root:
    python -m utils.test_gui_smoke
"""

import json
import tempfile
import tkinter as tk
from datetime import datetime
from pathlib import Path

import config.settings as settings_module
from gui.app_context import AppContext
from gui.main_window import MainWindow
from utils.helpers import today_str
from utils.test_attendance_manager import make_environment

NAMES = ["Test Student One", "Test Student Two", "Test Student Three"]


def check(label: str, condition: bool) -> bool:
    print(f"[{'PASS' if condition else 'FAIL'}] {label}")
    return bool(condition)


def main() -> int:
    try:
        probe = tk.Tk()
        probe.destroy()
    except tk.TclError as error:
        print(f"[SKIP] No display available: {error}")
        return 0

    results = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        temp_path = Path(temp)
        settings, registry, store = make_environment(temp, NAMES)
        for key, name in (("face_model", "face.yml"), ("label_map", "labels.json"),
                          ("emotion_model", "emotion.keras"), ("reports_dir", "reports")):
            settings["paths"][key] = str(temp_path / name)

        original_settings_file = settings_module.SETTINGS_FILE
        settings_module.SETTINGS_FILE = temp_path / "settings.json"
        app = None
        try:
            context = AppContext(settings)
            app = MainWindow(context)
            messages = {"error": [], "info": [], "warning": [], "text": []}
            app.show_error = lambda title, text: messages["error"].append(text)
            app.show_info = lambda title, text: messages["info"].append(text)
            app.show_warning = lambda title, text: messages["warning"].append(text)
            app.show_text = lambda title, text: messages["text"].append(text)
            app.ask_yes_no = lambda title, text: False
            app.update()

            # ---- window and tabs ----
            results.append(check("Window builds with 5 tabs",
                                 len(app.notebook.tabs()) == 5))
            rows = app.registration.tree.get_children()
            results.append(check("Registration tab lists the 3 registered students",
                                 len(rows) == 3))
            results.append(check("Students without images are flagged",
                                 all("Too few" in app.registration.tree.item(r, "values")[4]
                                     for r in rows)))
            results.append(check("Training tab reports untrained models",
                                 "Not trained" in app.training.face_status_var.get()
                                 and "Not trained" in app.training.emotion_status_var.get()))

            # ---- registration validation ----
            app.registration.name_var.set("Some Name")
            app.registration.consent_var.set(False)
            app.registration.start_new()
            results.append(check("Registration refused without consent",
                                 bool(messages["warning"])
                                 and not app.registration.is_capturing
                                 and len(registry.list_students()) == 3))
            app.registration.consent_var.set(True)
            app.registration.name_var.set("R2D2!")
            app.registration.start_new()
            results.append(check("Invalid name rejected, nobody registered",
                                 bool(messages["error"])
                                 and len(registry.list_students()) == 3))

            # ---- records ----
            today = today_str()
            store.append(today, [{"Student_ID": "Student_001",
                                  "Name": "Test Student One", "Date": today,
                                  "Time": "09:31:00", "Status": "Present",
                                  "Emotion": "happy"}])
            app.records.refresh()
            results.append(check("Records tab shows today's record and summary",
                                 len(app.records.tree.get_children()) == 1
                                 and "Present 1" in app.records.summary_var.get()))
            app.records.export_day()
            results.append(check("Export button creates the Excel file",
                                 (store.directory / "exports"
                                  / f"attendance_{today}.xlsx").exists()))
            app.records.verify_day()
            results.append(check("Verify reports no problems for a clean file",
                                 any("no problems" in m for m in messages["info"])))

            # ---- settings ----
            tab = app.settings_tab
            tab.start_var.set("10:00")
            tab.end_var.set("09:00")
            tab.save()
            results.append(check("Settings: end before start is rejected, nothing saved",
                                 any("later than start" in m for m in messages["error"])
                                 and not settings_module.SETTINGS_FILE.exists()))
            tab.start_var.set("8:15")
            tab.end_var.set("08:45")
            tab.threshold_var.set("50")
            tab.emotion_var.set(False)
            tab.save()
            saved = json.loads(settings_module.SETTINGS_FILE.read_text(encoding="utf-8"))
            results.append(check("Settings saved to the file (times cleaned to HH:MM)",
                                 saved["attendance_window"] == {"start_time": "08:15",
                                                                "end_time": "08:45"}
                                 and saved["face_recognition"]["confidence_threshold"] == 50.0
                                 and saved["emotion"]["enabled"] is False))
            results.append(check("New time window applies immediately",
                                 context.manager.window_status(
                                     datetime(2026, 11, 23, 8, 30)) == "OPEN"))
            tab.reset_window()
            results.append(check("Reset button fills 09:30 and 10:00 (not saved yet)",
                                 (tab.start_var.get(), tab.end_var.get())
                                 == ("09:30", "10:00")))

            app.notebook.select(app.records)
            app.update()
        finally:
            settings_module.SETTINGS_FILE = original_settings_file
            if app is not None:
                app.dashboard.shutdown()
                app.destroy()

    print()
    if all(results):
        print("GUI smoke test passed.")
        return 0
    print("Some checks failed. Fix the FAIL lines above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())