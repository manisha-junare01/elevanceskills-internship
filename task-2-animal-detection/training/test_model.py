"""Final evaluation on the unseen test split, or on one image of your choice.

python training/test_model.py
python training/test_model.py --image C:\\path\\photo.jpg
"""
import argparse

from validate_model import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", help="test a single image instead of the test split")
    args = parser.parse_args()
    if not args.image:
        evaluate("test")
        return

    from animal_classifier import count_animals
    from detector import AnimalDetector
    from image_processor import process_image

    _, detections, saved = process_image(AnimalDetector(), args.image)
    for item in detections:
        print(f"{item.name}: {item.confidence:.1%}")
    total, carnivores = count_animals(detections)
    print(f"Total: {total}  Carnivores: {carnivores}\nSaved: {saved}")


if __name__ == "__main__":
    main()
