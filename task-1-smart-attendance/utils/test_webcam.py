"""
test_webcam.py
Opens the webcam and shows live video so you can confirm it works.
Press Q in the video window to quit.

Run from the project root:
    python utils\\test_webcam.py
    python utils\\test_webcam.py 1      (to try camera index 1)
"""

import sys

import cv2


def main() -> int:
    camera_index = int(sys.argv[1]) if len(sys.argv) > 1 else 0

    # CAP_DSHOW opens faster and more reliably on Windows
    capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

    if not capture.isOpened():
        print(f"ERROR: Could not open camera index {camera_index}.")
        print("Check: camera connected, not used by another app "
              "(Zoom/Teams/Camera), and Windows camera privacy is ON "
              "for desktop apps.")
        capture.release()
        return 1

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera opened: {width}x{height}. Press Q to quit.")

    frame_count = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                print("ERROR: Camera opened but no frame was received.")
                return 1

            frame_count += 1
            cv2.putText(
                frame,
                f"Frame {frame_count} - press Q to quit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Webcam Test", frame)

            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    finally:
        # Always release the camera, even if an error happens
        capture.release()
        cv2.destroyAllWindows()

    print(f"Webcam test finished. Frames shown: {frame_count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())