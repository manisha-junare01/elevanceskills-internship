"""Self-tests. Optional: python training/test_models.py --image photo.jpg --nationality India"""
import argparse

import numpy as np
import torch

import common  # noqa: F401  (adds src to the import path)

from dress_colour_detector import colour_names
from image_processor import ImageProcessor
from nationality_manager import fields_for
from utils import age_model, emotion_model, path

parser = argparse.ArgumentParser()
parser.add_argument("--image")
parser.add_argument("--nationality", default="India")
args = parser.parse_args()

assert fields_for("india")[1] == {"age", "emotion", "dress"}
assert fields_for("U.S.A.")[1] == {"age", "emotion"}
assert fields_for("ivory coast")[1] == {"emotion", "dress"}
assert fields_for("Japan")[1] == {"emotion"}
print("Nationality rules: OK")
assert list(colour_names(np.array([[0, 255, 255], [110, 255, 255], [0, 0, 0]]))) == ["Red", "Blue", "Black"]
print("Colour naming: OK")
with torch.no_grad():
    assert emotion_model().eval()(torch.zeros(1, 1, 48, 48)).shape == (1, 7)
    assert age_model().eval()(torch.zeros(1, 3, 224, 224)).shape == (1, 1)
print("Model shapes: OK")
for key in ("emotion_weights", "age_weights"):
    print(key, "found" if path(key).exists() else "NOT TRAINED YET")
if args.image:
    print(ImageProcessor().analyse(args.image, args.nationality)[0])
