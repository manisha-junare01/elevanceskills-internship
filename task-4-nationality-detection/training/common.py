"""Shared dataset class and setup for the training scripts."""
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torch.utils.data import DataLoader, Dataset

from utils import ROOT, read_image


def write_split(file, rows):
    with open(file, "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(rows)
    print(f"{file.name}: {len(rows)} images")


class CsvImages(Dataset):
    def __init__(self, file, transform, augment=False):
        if not file.exists():
            raise SystemExit(f"{file} not found. Run the prepare script first.")
        with open(file, encoding="utf-8") as handle:
            self.rows = list(csv.reader(handle))
        self.transform, self.augment = transform, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        name, label = self.rows[i]
        image = read_image(ROOT / name)
        if self.augment and random.random() < 0.5:
            image = image[:, ::-1].copy()
        return self.transform(image), torch.tensor(int(label))


def loader(folder, split, transform, batch, train=False):
    return DataLoader(CsvImages(folder / f"{split}.csv", transform, train), batch_size=batch, shuffle=train)
