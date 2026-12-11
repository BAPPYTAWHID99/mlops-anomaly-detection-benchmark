"""Low-memory PyTorch datasets for MVTec AD and MVTec AD 2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    category: str
    label: int
    mask_path: Optional[Path] = None


def _images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.name.casefold(),
    )


def _find_mask(directory: Path, image_path: Path) -> Optional[Path]:
    candidates = (
        directory / f"{image_path.stem}_mask{image_path.suffix}",
        directory / f"{image_path.stem}_mask.png",
        directory / image_path.name,
    )
    return next((path for path in candidates if path.is_file()), None)


class _MVTecDataset(Dataset):
    """Load one category/split on demand; decoded images are never cached."""

    def __init__(
        self,
        root: str | Path,
        category: str,
        split: str,
        image_size: int = 224,
    ):
        self.root = Path(root)
        self.category = category
        self.split = split
        self.image_size = image_size
        if image_size != 224:
            raise ValueError("This benchmark protocol uses 224x224 input images.")
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset directory does not exist: {self.root}")
        self.records = self._discover()
        if not self.records:
            raise FileNotFoundError(
                f"No images found for category={category!r}, split={split!r} "
                f"under {self.root}"
            )

    def _discover(self) -> list[ImageRecord]:
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        with Image.open(record.path) as source:
            image = source.convert("RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.BILINEAR
            )
            image_array = np.asarray(image, dtype=np.float32).copy() / 255.0
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        mean = torch.tensor(IMAGE_MEAN, dtype=image_tensor.dtype).view(3, 1, 1)
        std = torch.tensor(IMAGE_STD, dtype=image_tensor.dtype).view(3, 1, 1)
        image_tensor = (image_tensor - mean) / std

        if record.mask_path is None:
            mask_tensor = torch.zeros(
                (self.image_size, self.image_size), dtype=torch.uint8
            )
        else:
            with Image.open(record.mask_path) as source:
                mask = source.convert("L").resize(
                    (self.image_size, self.image_size), Image.Resampling.NEAREST
                )
                mask_array = np.asarray(mask, dtype=np.uint8).copy()
            mask_tensor = torch.from_numpy((mask_array > 0).astype(np.uint8))

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "label": record.label,
            "category": record.category,
            "path": str(record.path),
        }


class MVTecADDataset(_MVTecDataset):
    """MVTec AD dataset: normal training images and labeled defect test images."""

    def __init__(
        self,
        root: str | Path = "dataset/mvtec_anomaly_detection",
        category: str = "bottle",
        split: str = "train",
        image_size: int = 224,
    ):
        super().__init__(root, category, split, image_size)

    def _discover(self) -> list[ImageRecord]:
        category_root = self.root / self.category
        if not category_root.is_dir():
            raise FileNotFoundError(f"Category directory does not exist: {category_root}")
        if self.split == "train":
            records = [
                ImageRecord(path, self.category, 0)
                for path in _images(category_root / "train" / "good")
            ]
        elif self.split == "test":
            records = []
            test_root = category_root / "test"
            for defect_dir in sorted(
                (path for path in test_root.iterdir() if path.is_dir()),
                key=lambda path: path.name.casefold(),
            ):
                label = int(defect_dir.name != "good")
                for path in _images(defect_dir):
                    mask_path = None
                    if label:
                        mask_path = _find_mask(
                            category_root / "ground_truth" / defect_dir.name, path
                        )
                        if mask_path is None:
                            raise FileNotFoundError(f"Missing ground-truth mask for {path}")
                    records.append(ImageRecord(path, self.category, label, mask_path))
        else:
            raise ValueError("MVTec AD split must be 'train' or 'test'.")
        return records


class MVTecAD2Dataset(_MVTecDataset):
    """MVTec AD 2; only train, validation, and labeled test_public are supported."""

    def __init__(
        self,
        root: str | Path = "dataset/mvtec_ad_2",
        category: str = "can",
        split: str = "train",
        image_size: int = 224,
    ):
        if split in {"test_private", "test_private_mixed"}:
            raise ValueError(
                "Private MVTec AD 2 test splits are unlabeled and intentionally excluded."
            )
        super().__init__(root, category, split, image_size)

    def _discover(self) -> list[ImageRecord]:
        category_root = self.root / self.category
        if not category_root.is_dir():
            raise FileNotFoundError(f"Category directory does not exist: {category_root}")
        if self.split in {"train", "validation"}:
            return [
                ImageRecord(path, self.category, 0)
                for path in _images(category_root / self.split / "good")
            ]
        if self.split != "test_public":
            raise ValueError(
                "MVTec AD 2 split must be 'train', 'validation', or 'test_public'."
            )

        split_root = category_root / "test_public"
        records = [
            ImageRecord(path, self.category, 0)
            for path in _images(split_root / "good")
        ]
        for path in _images(split_root / "bad"):
            mask_path = _find_mask(split_root / "ground_truth" / "bad", path)
            if mask_path is None:
                raise FileNotFoundError(f"Missing public ground-truth mask for {path}")
            records.append(ImageRecord(path, self.category, 1, mask_path))
        return records


def list_categories(root: str | Path) -> list[str]:
    """Return category directory names for a dataset root."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    return sorted(
        (path.name for path in root.iterdir() if path.is_dir()),
        key=str.casefold,
    )


def build_dataset(
    root: str | Path,
    dataset: str,
    category: str,
    split: str,
    image_size: int = 224,
) -> _MVTecDataset:
    """Construct the dataset implementation matching the requested benchmark."""
    if dataset == "mvtec_ad":
        return MVTecADDataset(root, category, split, image_size)
    if dataset == "mvtec_ad2":
        return MVTecAD2Dataset(root, category, split, image_size)
    raise ValueError("dataset must be 'mvtec_ad' or 'mvtec_ad2'.")
