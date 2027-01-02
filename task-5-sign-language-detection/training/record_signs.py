"""Record your own word samples with the webcam.

python training/record_signs.py --word "Yes" --count 30
SPACE records one 2.5 second sample, Q quits. Videos are not saved, only landmarks.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import cv2
import numpy as np

from hand_detector import HandDetector, draw_hands, frame_features
from utils import ROOT, load_config
from webcam_processor import open_camera


def main():
    config = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--word", required=True, choices=config["words"])
    parser.add_argument("--count", type=int, default=30)
    args = parser.parse_args()
    folder = ROOT / "dataset" / "raw" / "words" / args.word
    folder.mkdir(parents=True, exist_ok=True)
    detector = HandDetector()
    camera = open_camera(config["prediction"]["camera_index"])
    saved, until, frames = 0, 0.0, []
    try:
        while saved < args.count:
            success, frame = camera.read()
            if not success:
                break
            hands = detector.detect(frame)
            recording = time.time() < until
            if recording and hands:
                frames.append(frame_features(hands, frame.shape[1], frame.shape[0]))
            elif until and not recording:
                if len(frames) >= 8:
                    np.save(folder / f"me_{int(time.time() * 1000)}.npy", np.array(frames))
                    saved += 1
                else:
                    print("Hands not seen well. Try again.")
                until, frames = 0.0, []
            view = cv2.flip(draw_hands(frame, hands), 1)
            state = "RECORDING" if recording else "SPACE = record, Q = quit"
            cv2.putText(view, f"{args.word} {saved}/{args.count}  {state}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow("Record signs", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and not recording:
                until = time.time() + 2.5
    finally:
        camera.release()
        cv2.destroyAllWindows()
    print(f"Saved {saved} samples in {folder}")


if __name__ == "__main__":
    main()
