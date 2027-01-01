"""Test one cropped eye image."""
import argparse

import cv2

from src.drowsiness_classifier import DrowsinessClassifier
from src.utils import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    image = cv2.imread(parser.parse_args().image)
    if image is None:
        raise SystemExit("Cannot read image.")
    print(DrowsinessClassifier(load_config()).predict([image]))


if __name__ == "__main__":
    main()
