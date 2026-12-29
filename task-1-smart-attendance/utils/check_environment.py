"""
check_environment.py
Checks that Python and all libraries needed by the Smart Attendance
project are installed correctly.

Run from the project root:
    python utils\\check_environment.py
"""

import importlib
import os
import sys

# Hide TensorFlow's very long startup messages (must be set before import)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

REQUIRED_PYTHON = (3, 11)

# (import name, pip package name)
PACKAGES = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("cv2", "opencv-contrib-python"),
    ("sklearn", "scikit-learn"),
    ("tensorflow", "tensorflow"),
    ("PIL", "Pillow"),
    ("matplotlib", "matplotlib"),
    ("openpyxl", "openpyxl"),
]


def report(ok: bool, message: str) -> bool:
    """Print a PASS/FAIL line and return the result."""
    print(f"[{'PASS' if ok else 'FAIL'}] {message}")
    return ok


def check_python() -> bool:
    """Python must be 3.11.x."""
    version = sys.version_info
    ok = (version.major, version.minor) == REQUIRED_PYTHON
    text = f"Python {version.major}.{version.minor}.{version.micro}"
    if not ok:
        text += " (expected 3.11.x)"
    return report(ok, text)


def check_virtual_env() -> bool:
    """Warn if we are not running inside a virtual environment."""
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    text = "Virtual environment is active"
    if not in_venv:
        text = "Virtual environment is NOT active (activate attendance_env)"
    return report(in_venv, text)


def check_packages() -> bool:
    """Import each package and print its version."""
    all_ok = True
    for import_name, pip_name in PACKAGES:
        try:
            module = importlib.import_module(import_name)
            version = getattr(module, "__version__", "unknown version")
            report(True, f"{pip_name} {version}")
        except Exception as error:  # noqa: BLE001 - we want any import error
            report(False, f"{pip_name} could not be imported: {error}")
            all_ok = False
    return all_ok


def check_opencv_extras() -> bool:
    """LBPH needs cv2.face; Haar needs its XML file."""
    try:
        import cv2
    except Exception as error:  # noqa: BLE001
        return report(False, f"OpenCV not available: {error}")

    has_lbph = hasattr(cv2, "face") and hasattr(
        cv2.face, "LBPHFaceRecognizer_create"
    )
    ok_lbph = report(
        has_lbph,
        "LBPH face recognizer available (cv2.face)"
        if has_lbph
        else "cv2.face missing - uninstall opencv-python and install "
        "opencv-contrib-python",
    )

    cascade_path = os.path.join(
        cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
    )
    ok_cascade = report(
        os.path.exists(cascade_path), "Haar face cascade file found"
    )
    return ok_lbph and ok_cascade


def check_tkinter() -> bool:
    """Tkinter ships with Python; check it imports."""
    try:
        import tkinter

        return report(True, f"Tkinter {tkinter.TkVersion}")
    except Exception as error:  # noqa: BLE001
        return report(False, f"Tkinter not available: {error}")


def check_tensorflow_devices() -> bool:
    """Just list what TensorFlow can use (CPU is fine)."""
    try:
        import tensorflow as tf

        devices = [d.device_type for d in tf.config.list_physical_devices()]
        return report(True, f"TensorFlow devices: {', '.join(devices)}")
    except Exception as error:  # noqa: BLE001
        return report(False, f"TensorFlow device check failed: {error}")


def main() -> int:
    print("=== Smart Attendance - Environment Check ===\n")
    results = [
        check_python(),
        check_virtual_env(),
        check_packages(),
        check_opencv_extras(),
        check_tkinter(),
        check_tensorflow_devices(),
    ]
    print()
    if all(results):
        print("All checks passed. You are ready for the next step.")
        return 0
    print("Some checks failed. Fix the FAIL lines above and run again.")
    return 1


if __name__ == "__main__":
    sys.exit(main())