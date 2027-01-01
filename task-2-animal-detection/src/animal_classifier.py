from animal_config import CARNIVOROUS_CLASSES, GREEN, RED


def is_carnivore(name):
    return name.lower() in CARNIVOROUS_CLASSES


def box_colour(name):
    return RED if is_carnivore(name) else GREEN


def count_animals(detections):
    """Return (total animals, carnivorous animals)."""
    return len(detections), sum(is_carnivore(d.name) for d in detections)
