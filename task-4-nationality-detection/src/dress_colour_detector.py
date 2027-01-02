"""Dominant clothing colour: torso below the face, GrabCut, skin removal, HSV voting."""
import cv2
import numpy as np

NOT_VISIBLE = "Clothing not clearly visible"


def colour_names(hsv):
    """Map an (N, 3) array of OpenCV HSV pixels to colour names."""
    h, s, v = (hsv[:, i].astype(int) for i in range(3))
    red = (h < 8) | (h >= 170)
    warm = (h >= 8) & (h < 23)
    rules = [
        (v < 50, "Black"), ((s < 40) & (v > 170), "White"), (s < 40, "Grey"),
        (red & (s < 160) & (v > 150), "Pink"), (red, "Red"),
        (warm & (v < 170), "Brown"), (warm, "Orange"),
        (h < 35, "Yellow"), (h < 85, "Green"), (h < 130, "Blue"), (h < 150, "Purple"),
    ]
    return np.select([r[0] for r in rules], [r[1] for r in rules], default="Pink")


def detect_dress_colour(bgr, face):
    x, y, w, h = face
    height, width = bgr.shape[:2]
    top, bottom = y + int(1.4 * h), min(y + int(3.5 * h), height)
    left, right = max(x - w // 2, 0), min(x + w + w // 2, width)
    if bottom - top < 0.5 * h or right - left < w:
        return NOT_VISIBLE

    # GrabCut seeds: corners beside the head are background, the chest centre is clothing.
    x0, x1 = max(x - w, 0), min(x + 2 * w, width)
    area = bgr[y:bottom, x0:x1]
    scale = min(1.0, 300 / max(area.shape[:2]))
    small = cv2.resize(area, None, fx=scale, fy=scale)

    def px(value, origin):
        return max(int((value - origin) * scale), 0)

    mask = np.full(small.shape[:2], cv2.GC_PR_BGD, np.uint8)
    torso = (slice(px(top, y), None), slice(px(left, x0), px(right, x0)))
    mask[torso] = cv2.GC_PR_FGD
    mask[px(top + h // 4, y):, px(x + w // 4, x0):px(x + 3 * w // 4, x0)] = cv2.GC_FGD
    mask[:px(y + h, y), :px(x - w // 4, x0)] = cv2.GC_BGD
    mask[:px(y + h, y), px(x + 5 * w // 4, x0):] = cv2.GC_BGD
    cv2.setRNGSeed(0)
    cv2.grabCut(small, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    person = np.zeros(mask.shape, bool)
    person[torso] = (mask[torso] == cv2.GC_FGD) | (mask[torso] == cv2.GC_PR_FGD)

    # Remove pixels close to this person's own face colour (neck, arms, hands).
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(float)
    centre = bgr[y + h // 4:y + 3 * h // 4, x + w // 4:x + 3 * w // 4]
    skin = np.median(cv2.cvtColor(centre, cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0)
    person &= np.linalg.norm(lab - skin, axis=2) > 18

    if person.sum() < 0.15 * person[torso].size:
        return NOT_VISIBLE
    names, counts = np.unique(colour_names(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[person]), return_counts=True)
    return str(names[counts.argmax()])
