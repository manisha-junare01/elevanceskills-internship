"""Face detection with OpenCV's bundled Haar cascade."""
import cv2


class FaceDetector:
    def __init__(self):
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if self.cascade.empty():
            raise RuntimeError("Could not load the face detection file.")

    def detect(self, bgr):
        """Return the largest face as (x, y, w, h), or None."""
        gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        faces = self.cascade.detectMultiScale(gray, 1.1, 5, minSize=(48, 48))
        if len(faces) == 0:
            return None
        return tuple(int(v) for v in max(faces, key=lambda f: f[2] * f[3]))


def crop(bgr, box, margin=0.0):
    x, y, w, h = box
    dx, dy = int(w * margin), int(h * margin)
    return bgr[max(y - dy, 0):y + h + dy, max(x - dx, 0):x + w + dx]


def is_blurry(face):
    gray = cv2.resize(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY), (128, 128))
    return cv2.Laplacian(gray, cv2.CV_64F).var() < 30
