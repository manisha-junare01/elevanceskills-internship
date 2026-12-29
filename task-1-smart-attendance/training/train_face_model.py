"""
train_face_model.py
Trains and evaluates the LBPH face recognition model.

Run from the project root:
    python -m training.train_face_model

All numbers it prints come from YOUR data and YOUR run. Nothing is
pre-filled.
"""

import json
import logging
from datetime import datetime

import cv2
import matplotlib

matplotlib.use("Agg")  # save plots to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split  # noqa: E402

from config.settings import ensure_directories, load_settings, resolve_path  # noqa: E402
from core.face_recognizer import FaceRecognizer  # noqa: E402
from core.student_registry import StudentRegistry  # noqa: E402
from utils.logger import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

MIN_IMAGES_PER_STUDENT = 10
RANDOM_SEED = 42


def load_dataset(settings, registry):
    """Return (images, student_ids, skipped) read from dataset/students."""
    size = settings["face_recognition"]["image_size"]
    images, ids, skipped = [], [], []
    for student in registry.list_students():
        student_id = student["student_id"]
        folder = registry.student_folder(student_id)
        files = sorted(folder.glob("*.jpg")) if folder.exists() else []
        loaded = []
        for path in files:
            image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8),
                                 cv2.IMREAD_GRAYSCALE)
            if image is None:
                logger.warning("Unreadable image skipped: %s", path)
                continue
            if image.shape != (size, size):
                image = cv2.resize(image, (size, size),
                                   interpolation=cv2.INTER_AREA)
            loaded.append(image)
        if len(loaded) < MIN_IMAGES_PER_STUDENT:
            skipped.append((student_id, len(loaded)))
            continue
        images.extend(loaded)
        ids.extend([student_id] * len(loaded))
    return images, ids, skipped


def sequential_split(ids, test_fraction):
    """Test set = the LAST part of each student's images (capture order)."""
    train_idx, test_idx = [], []
    for student_id in sorted(set(ids)):
        positions = [i for i, sid in enumerate(ids) if sid == student_id]
        n_test = max(1, round(test_fraction * len(positions)))
        train_idx += positions[:-n_test]
        test_idx += positions[-n_test:]
    return train_idx, test_idx


def evaluate_split(settings, images, ids, train_idx, test_idx):
    """Train on train_idx, predict test_idx. Returns true, predicted, distances."""
    recognizer = FaceRecognizer(settings)
    recognizer.fit([images[i] for i in train_idx],
                   [ids[i] for i in train_idx])
    true, predicted, distances = [], [], []
    for i in test_idx:
        student_id, distance = recognizer.predict_raw(images[i])
        true.append(ids[i])
        predicted.append(student_id)
        distances.append(distance)
    return true, predicted, np.array(distances)


def show_results(title, true, predicted, classes):
    accuracy = accuracy_score(true, predicted)
    print(f"\n=== {title} ===")
    print(f"Test images: {len(true)}   Accuracy: {accuracy * 100:.1f}%")
    print(classification_report(true, predicted, labels=classes,
                                zero_division=0))
    return accuracy


def save_confusion_matrix(true, predicted, classes, title, path):
    matrix = confusion_matrix(true, predicted, labels=classes)
    figure, axis = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay(matrix, display_labels=classes).plot(
        ax=axis, cmap="Blues", colorbar=False, xticks_rotation=45)
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def unknown_distances(settings, images, ids):
    """
    Leave-one-student-out: train WITHOUT student S, then measure distances
    for S's images. Those faces are 'unknown' to the model.
    """
    distances = []
    for held_out in sorted(set(ids)):
        train_idx = [i for i, sid in enumerate(ids) if sid != held_out]
        test_idx = [i for i, sid in enumerate(ids) if sid == held_out]
        recognizer = FaceRecognizer(settings)
        recognizer.fit([images[i] for i in train_idx],
                       [ids[i] for i in train_idx])
        for i in test_idx:
            distances.append(recognizer.predict_raw(images[i])[1])
    return np.array(distances)


def analyse_thresholds(known_distances, known_correct, unknown_dists):
    """
    For each threshold t:
      FRR = known faces NOT correctly accepted (rejected or wrong person)
      FAR = unknown faces wrongly accepted
    Returns (rows, best_row) where best minimises FAR + FRR.
    """
    low = int(np.floor(min(known_distances.min(), unknown_dists.min())))
    high = int(np.ceil(max(known_distances.max(), unknown_dists.max())))
    rows = []
    for t in range(low, high + 1):
        accepted_correct = known_correct & (known_distances <= t)
        frr = 1.0 - float(accepted_correct.mean())
        far = float((unknown_dists <= t).mean())
        rows.append((t, far, frr))
    best = min(rows, key=lambda row: (row[1] + row[2], row[0]))
    return rows, best


def save_distance_histogram(known_distances, unknown_dists, threshold, path):
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.hist(known_distances, bins=30, alpha=0.6, label="Known students")
    axis.hist(unknown_dists, bins=30, alpha=0.6, label="Unknown faces")
    axis.axvline(threshold, color="red", linestyle="--",
                 label=f"Suggested threshold = {threshold}")
    axis.set_xlabel("LBPH distance (lower = better match)")
    axis.set_ylabel("Number of images")
    axis.set_title("Distance distribution")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> int:
    setup_logging()
    settings = load_settings()
    ensure_directories(settings)
    registry = StudentRegistry(settings)
    reports_dir = resolve_path(settings, "reports_dir")
    reports_dir.mkdir(parents=True, exist_ok=True)
    test_fraction = settings["face_recognition"]["test_split"]
    names = {s["student_id"]: s["name"] for s in registry.list_students()}

    # ---------- load data ----------
    images, ids, skipped = load_dataset(settings, registry)
    for student_id, count in skipped:
        print(f"WARNING: {student_id} skipped, only {count} images "
              f"(need {MIN_IMAGES_PER_STUDENT}+).")
    classes = sorted(set(ids))
    if len(classes) < 2:
        print("ERROR: need at least 2 students with enough images. "
              "Register more students first.")
        return 1

    print("Students used for training:")
    for student_id in classes:
        print(f"  {student_id} ({names.get(student_id, '?')}): "
              f"{ids.count(student_id)} images")
    if len(classes) < 3:
        print("NOTE: with fewer than 3 students the Unknown-person test is weak.")

    # ---------- A. random split ----------
    indices = list(range(len(images)))
    train_r, test_r = train_test_split(
        indices, test_size=test_fraction, stratify=ids,
        random_state=RANDOM_SEED)
    true_r, pred_r, dist_r = evaluate_split(settings, images, ids, train_r, test_r)
    acc_r = show_results("Random 80/20 split (optimistic)", true_r, pred_r, classes)
    save_confusion_matrix(true_r, pred_r, classes, "Random split",
                          reports_dir / "face_confusion_random.png")

    # ---------- B. sequential split ----------
    train_s, test_s = sequential_split(ids, test_fraction)
    true_s, pred_s, _ = evaluate_split(settings, images, ids, train_s, test_s)
    acc_s = show_results("Sequential split: last images held out (stricter)",
                         true_s, pred_s, classes)
    save_confusion_matrix(true_s, pred_s, classes, "Sequential split",
                          reports_dir / "face_confusion_sequential.png")

    # ---------- C/D. unknown faces and threshold ----------
    unknown = unknown_distances(settings, images, ids)
    known_correct = np.array(true_r) == np.array(pred_r)
    rows, best = analyse_thresholds(dist_r, known_correct, unknown)

    print("\n=== Threshold analysis ===")
    print("Known-face distance:   median "
          f"{np.median(dist_r):.1f}, 95th percentile {np.percentile(dist_r, 95):.1f}")
    print("Unknown-face distance: median "
          f"{np.median(unknown):.1f}, 5th percentile {np.percentile(unknown, 5):.1f}")
    step = max(1, round(len(rows) / 15))
    print(f"{'Threshold':>9}  {'FAR (unknown accepted)':>24}  {'FRR (known rejected)':>22}")
    for t, far, frr in rows[::step]:
        print(f"{t:>9}  {far * 100:>23.1f}%  {frr * 100:>21.1f}%")
    suggested, far_best, frr_best = best
    print(f"\nSuggested threshold: {suggested} "
          f"(FAR {far_best * 100:.1f}%, FRR {frr_best * 100:.1f}%)")
    print(f"Threshold currently in settings.json: "
          f"{settings['face_recognition']['confidence_threshold']}")
    save_distance_histogram(dist_r, unknown, suggested,
                            reports_dir / "face_distance_histogram.png")

    # ---------- E. final model on ALL images ----------
    final = FaceRecognizer(settings)
    final.fit(images, ids)
    final.save()

    report = {
        "trained_on": datetime.now().isoformat(timespec="seconds"),
        "algorithm": "LBPH radius=1 neighbors=8 grid=8x8, grayscale + histogram equalization",
        "students": {sid: ids.count(sid) for sid in classes},
        "total_images": len(images),
        "test_fraction": test_fraction,
        "random_split": {"test_images": len(true_r), "accuracy": float(acc_r)},
        "sequential_split": {"test_images": len(true_s), "accuracy": float(acc_s)},
        "unknown_test_images": int(len(unknown)),
        "suggested_threshold": int(suggested),
        "suggested_threshold_far": float(far_best),
        "suggested_threshold_frr": float(frr_best),
        "threshold_in_settings": settings["face_recognition"]["confidence_threshold"],
        "notes": [
            "Random split is optimistic: consecutive webcam images are near-duplicates.",
            "Unknown faces here are other registered students, not strangers, "
            "captured in the same session and lighting.",
        ],
    }
    report_path = reports_dir / "face_model_report.json"
    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print(f"\nModel saved:  {final.model_path}")
    print(f"Report saved: {report_path}")
    print("Confusion matrices and histogram saved in the reports folder.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())