from datetime import datetime

from hand_detector import draw_hands, frame_features
from utils import ROOT, read_image, save_image


def process_image(detector, predictor, path):
    """A still photo can only show a static sign, so this uses the letter model."""
    image = read_image(path)
    hands = detector.detect(image)
    if not hands:
        return image, None, 0.0, "No hand detected. Use a clear, well lit photo."
    height, width = image.shape[:2]
    label, confidence = predictor.letter(frame_features(hands, width, height))
    processed = draw_hands(image, hands)
    name = f"result_{datetime.now():%Y%m%d_%H%M%S}.jpg"
    save_image(ROOT / "outputs" / "images" / name, processed)
    message = f"Letter {label} detected." if label else "Sign not recognised."
    return processed, label, confidence, message
