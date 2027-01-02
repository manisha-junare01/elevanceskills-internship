"""Test accuracy, per-class precision/recall and confusion matrix."""
import json

import torch

from common import loader
from utils import DEVICE, EMOTIONS, emotion_model, emotion_tensor, load_weights, path

model = load_weights(emotion_model(), path("emotion_weights"))
matrix = torch.zeros(len(EMOTIONS), len(EMOTIONS), dtype=torch.int64)
with torch.no_grad():
    for images, labels in loader(path("emotion_data"), "test", emotion_tensor, 64):
        for true, guess in zip(labels, model(images.to(DEVICE)).argmax(1).cpu()):
            matrix[true, guess] += 1
report = {"test_accuracy": (matrix.diag().sum() / matrix.sum()).item(), "classes": {},
          "confusion_matrix_rows_are_true": matrix.tolist()}
for i, name in enumerate(EMOTIONS):
    report["classes"][name] = {
        "precision": (matrix[i, i] / matrix[:, i].sum().clamp(min=1)).item(),
        "recall": (matrix[i, i] / matrix[i].sum().clamp(min=1)).item()}
path("results").mkdir(parents=True, exist_ok=True)
(path("results") / "emotion_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
