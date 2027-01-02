"""Runs the full workflow for one image."""
from age_predictor import AgePredictor
from dress_colour_detector import detect_dress_colour
from emotion_detector import EmotionDetector
from face_detector import FaceDetector, crop, is_blurry
from nationality_manager import fields_for
from utils import read_image


class ImageProcessor:
    def __init__(self):
        self.faces = FaceDetector()
        self.emotion = None
        self.age = None

    def analyse(self, file, nationality):
        name, fields = fields_for(nationality)
        image = read_image(file)
        box = self.faces.detect(image)
        if box is None:
            raise ValueError("No face found. Use a clear, front-facing photo.")
        if is_blurry(crop(image, box)):
            raise ValueError("The face is too blurry. Please use a clearer photo.")
        result = {"Nationality": name}
        if "age" in fields:
            try:
                self.age = self.age or AgePredictor()
                result["Estimated Age"] = f"{self.age.predict(crop(image, box, 0.1))} years (estimate)"
            except FileNotFoundError as error:
                result["Estimated Age"] = str(error)
        try:
            self.emotion = self.emotion or EmotionDetector()
            label, confidence = self.emotion.predict(crop(image, box))
            result["Emotion"] = label
            result["Emotion Confidence"] = f"{confidence:.1%}"
        except FileNotFoundError as error:
            result["Emotion"] = str(error)
        if "dress" in fields:
            result["Dress Colour"] = detect_dress_colour(image, box)
        return result, box
