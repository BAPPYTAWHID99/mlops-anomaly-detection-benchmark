"""Visualize real model scores under simulated deployment image shifts."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data_loader import (
    IMAGE_MEAN,
    IMAGE_STD,
    MVTecAD2Dataset,
    MVTecADDataset,
)
from src.models import DiagonalGaussianResNet18


def _as_rgb_uint8(normalized_image: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGE_MEAN, dtype=normalized_image.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGE_STD, dtype=normalized_image.dtype).view(3, 1, 1)
    rgb = ((normalized_image.cpu() * std) + mean).clamp(0, 1)
    return np.rint(rgb.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def _apply_shift(image: np.ndarray, shift: str) -> np.ndarray:
    if shift == "original":
        return image.copy()
    if shift == "brightness":
        return cv2.convertScaleAbs(image, alpha=1.3, beta=0)
    if shift == "contrast":
        return np.clip(
            image.astype(np.float32) * 0.8 + 0.2 * 127.5, 0, 255
        ).astype(np.uint8)
    raise ValueError(f"Unsupported image shift: {shift}")


def _normalize_rgb(image: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor(IMAGE_MEAN, dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGE_STD, dtype=tensor.dtype).view(3, 1, 1)
    return (tensor - mean) / std


def _dataset(dataset_name: str, data_root: Path, category: str, split: str):
    if dataset_name == "mvtec_ad":
        return MVTecADDataset(data_root / "mvtec_anomaly_detection", category, split)
    return MVTecAD2Dataset(data_root / "mvtec_ad_2", category, split)


def plot_qualitative(
    dataset_name: str = "mvtec_ad",
    category: str = "bottle",
    data_root: str | Path = "dataset",
    output_path: str | Path = "results/figure_qualitative.pdf",
    max_train_images: int = 100,
    seed: int = 42,
    cpu_threads: int = 4,
    pretrained: bool = True,
) -> tuple[Path, Path]:
    data_root = Path(data_root)
    training = _dataset(dataset_name, data_root, category, "train")
    test_split = "test" if dataset_name == "mvtec_ad" else "test_public"
    testing = _dataset(dataset_name, data_root, category, test_split)
    normal_indices = [
        index for index, record in enumerate(testing.records) if record.label == 0
    ]
    defect_indices = [
        index for index, record in enumerate(testing.records) if record.label == 1
    ]
    if not normal_indices or not defect_indices:
        raise ValueError(f"{category} must have normal and defective public test images.")
    if max_train_images < 1:
        raise ValueError("max_train_images must be at least one.")

    train_count = min(max_train_images, len(training))
    train_loader = DataLoader(
        Subset(training, range(train_count)),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )
    torch.set_num_threads(max(1, cpu_threads))
    model = DiagonalGaussianResNet18(
        image_size=224,
        pretrained=pretrained,
        device="cpu",
    )
    model.fit(train_loader)

    rng = np.random.default_rng(seed)
    selected = [
        int(rng.choice(normal_indices)),
        int(rng.choice(defect_indices)),
    ]
    samples = [testing[index] for index in selected]
    shifts = ("original", "brightness", "contrast")
    column_titles = ("Original", "Brightness +30%", "Contrast -20%")
    figure, axes = plt.subplots(2, 3, figsize=(9.0, 5.5), constrained_layout=True)

    for row, sample in enumerate(samples):
        source = _as_rgb_uint8(sample["image"])
        for column, (shift, title) in enumerate(zip(shifts, column_titles)):
            shifted = _apply_shift(source, shift)
            score, _ = model.predict_image(_normalize_rgb(shifted))
            axis = axes[row, column]
            axis.imshow(shifted)
            axis.set_title(title if row == 0 else "")
            axis.text(
                0.03,
                0.04,
                f"Anomaly score: {score:.3f}",
                transform=axis.transAxes,
                color="white",
                fontsize=8,
                bbox={"facecolor": "black", "alpha": 0.65, "pad": 3},
            )
            axis.set_ylabel("Normal" if column == 0 and row == 0 else (
                "Defective" if column == 0 else ""
            ))
            axis.set_xticks([])
            axis.set_yticks([])

    figure.suptitle(f"{dataset_name} / {category}: score response to image shifts")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() != ".pdf":
        raise ValueError("The qualitative figure output path must use the .pdf extension.")
    png_path = output_path.with_suffix(".png")
    figure.savefig(output_path, bbox_inches="tight")
    figure.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path, png_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("mvtec_ad", "mvtec_ad2"), default="mvtec_ad")
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--data-root", default="dataset")
    parser.add_argument("--output", default="results/figure_qualitative.pdf")
    parser.add_argument("--max-train-images", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()
    pdf_path, png_path = plot_qualitative(
        dataset_name=args.dataset,
        category=args.category,
        data_root=args.data_root,
        output_path=args.output,
        max_train_images=args.max_train_images,
        seed=args.seed,
        cpu_threads=args.cpu_threads,
        pretrained=not args.no_pretrained,
    )
    print(f"Saved qualitative figures: {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
