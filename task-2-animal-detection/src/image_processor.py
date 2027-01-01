import cv2

from animal_classifier import box_colour, is_carnivore
from utils import output_path, read_image, save_image


def draw_detections(frame, detections):
    """Return a copy of the frame with coloured boxes and labels."""
    output = frame.copy()
    height, width = output.shape[:2]
    scale = max(0.5, min(width, height) / 900)
    thickness = max(2, int(scale * 2.5))
    for item in detections:
        x1, y1, x2, y2 = item.box
        colour = box_colour(item.name)
        cv2.rectangle(output, (x1, y1), (x2, y2), colour, thickness)
        label = f"{item.name} {item.confidence:.0%}"
        (text_w, text_h), base = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        top = max(0, y1 - text_h - base - 4)
        left = max(0, min(x1, width - text_w - 6))
        cv2.rectangle(output, (left, top),
                      (left + text_w + 6, top + text_h + base + 4), colour, -1)
        cv2.putText(output, label, (left + 3, top + text_h + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255),
                    thickness, cv2.LINE_AA)
    return output


def process_image(detector, path):
    """Detect animals, save the result and return (image, detections, saved path)."""
    image = read_image(path)
    detections = detector.detect(image)
    processed = draw_detections(image, detections)
    saved = output_path("images", path, ".jpg")
    save_image(saved, processed)

    report = output_path("results", path, ".csv")
    with open(report, "w", encoding="utf-8") as file:
        file.write("animal,confidence,carnivorous,x1,y1,x2,y2\n")
        for item in detections:
            file.write(f"{item.name},{item.confidence:.3f},{is_carnivore(item.name)},"
                       f"{','.join(map(str, item.box))}\n")
    return processed, detections, saved
