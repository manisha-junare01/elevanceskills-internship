import cv2

from src.age_predictor import AgePredictor
from src.drowsiness_classifier import DrowsinessClassifier
from src.face_detector import FaceDetector, eye_crops, eye_distance, face_crop
from src.person_detector import PersonDetector
from src.utils import load_config

COLORS = {"SLEEPING": (0, 0, 255), "AWAKE": (0, 200, 0), "UNKNOWN": (0, 200, 255)}

def match_faces(boxes, faces):
    """Give each person one face, taking the best matches first."""
    pairs = []
    for p, (x1, y1, x2, y2) in enumerate(boxes):
        for f, face in enumerate(faces):
            cx, cy = face[0] + face[2] / 2, face[1] + face[3] / 2
            if x1 <= cx <= x2 and y1 <= cy <= y1 + 0.65 * (y2 - y1):
                pairs.append((abs(cx - (x1 + x2) / 2) + (cy - y1), p, f))
    matches, used = {}, set()
    for _, p, f in sorted(pairs):
        if p not in matches and f not in used:
            matches[p] = f
            used.add(f)
    return matches


class ImageProcessor:
    def __init__(self):
        self.config = load_config()
        self.persons = PersonDetector(self.config)
        self.faces = FaceDetector(self.config)
        self.drowsiness = DrowsinessClassifier(self.config)
        self.ages = AgePredictor(self.config)

    def process(self, frame):
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        output = frame.copy()
        faces = self.faces.detect(frame)
        boxes = sorted(self.persons.detect(frame))
        matches = match_faces(boxes, faces)
        people = []
        for index, box in enumerate(boxes):
            number, status, age = index + 1, "UNKNOWN", None
            if index in matches:
                face = faces[matches[index]]
                if eye_distance(face) >= self.config["min_eye_distance"]:
                    status = self.drowsiness.predict(eye_crops(frame, face))
                    age = self.ages.predict(face_crop(frame, face))
            people.append({"person": number, "status": status, "age": age})
            x1, y1, x2, y2 = box
            color = COLORS[status]
            age_text = "Age Not Detected" if age is None else f"Age {age}"
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 3)
            cv2.putText(output, f"P{number} {status} {age_text}", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return output, people
