from dataclasses import dataclass


@dataclass
class Box:
    name: str
    confidence: float
    box: tuple  # (x1, y1, x2, y2) in pixels
