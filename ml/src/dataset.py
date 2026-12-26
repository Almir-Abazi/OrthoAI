import csv
from pathlib import Path

import torch
from PIL import Image, ImageFile
from image_io import to_rgb8
from torch.utils.data import Dataset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(size: int = 384, train: bool = False, strong: bool = False):
    common = [
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    if not train:
        return transforms.Compose(common)
    if strong:
        return transforms.Compose(
            [
                transforms.Resize((size, size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(degrees=15, translate=(0.06, 0.06), scale=(0.9, 1.15)),
                transforms.ColorJitter(brightness=0.3, contrast=0.4),
                transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.2),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class FracAtlasDataset(Dataset):
    def __init__(self, split_csv: Path, data_root: Path, size: int = 384,
                 train: bool = False, limit: int | None = None, strong: bool = False):
        self.data_root = Path(data_root)
        self.tf = build_transforms(size, train, strong)
        with Path(split_csv).open(newline="", encoding="utf-8") as fh:
            self.rows = list(csv.DictReader(fh))
        if limit:
            pos = [r for r in self.rows if r["fractured"] == "1"][: limit // 2]
            neg = [r for r in self.rows if r["fractured"] == "0"][: limit - len(pos)]
            self.rows = pos + neg

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        with Image.open(self.data_root / row["path"]) as im:
            img = self.tf(to_rgb8(im))
        label = torch.tensor(float(row["fractured"]), dtype=torch.float32)
        return img, label

    @property
    def pos_weight(self) -> torch.Tensor:
        pos = sum(1 for r in self.rows if r["fractured"] == "1")
        neg = len(self.rows) - pos
        return torch.tensor([neg / max(1, pos)], dtype=torch.float32)

    def label_counts(self) -> tuple[int, int]:
        pos = sum(1 for r in self.rows if r["fractured"] == "1")
        return pos, len(self.rows) - pos
