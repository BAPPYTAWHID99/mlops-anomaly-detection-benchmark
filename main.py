"""Run the CPU deployment-aware MVTec anomaly detection benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.data_loader import MVTecAD2Dataset, MVTecADDataset, list_categories
from src.metrics import (
    evaluate_auroc,
    measure_performance,
    pixel_auroc,
    pixel_pro,
    test_calibration_stability,
)
from src.models import DiagonalGaussianResNet18


def _limit_indices(dataset, maximum: int, stratified: bool = False) -> list[int]:
    indices = list(range(len(dataset)))
    if maximum <= 0 or len(indices) <= maximum:
        return indices
    if not stratified:
        return indices[:maximum]

    labels = sorted({record.label for record in dataset.records})
    groups = {
        label: [index for index, record in enumerate(dataset.records) if record.label == label]
        for label in labels
    }
    selected = []
    per_label = maximum // len(labels)
    for label in labels:
        selected.extend(groups[label][:per_label])
    remaining = maximum - len(selected)
    for label in labels:
        already_selected = sum(dataset.records[index].label == label for index in selected)
        additional = min(len(groups[label]) - already_selected, remaining)
        selected.extend(
            groups[label][already_selected : already_selected + additional]
        )
        remaining -= additional
        if remaining == 0:
            break
    return sorted(selected)


def _dataset(dataset_name: str, data_root: Path, category: str, split: str):
    if dataset_name == "mvtec_ad":
        return MVTecADDataset(data_root / "mvtec_anomaly_detection", category, split)
    return MVTecAD2Dataset(data_root / "mvtec_ad_2", category, split)


def _append_report(row: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame([row])
    if output_path.exists():
        existing = pd.read_csv(output_path)
        new_row = pd.concat((existing, new_row), ignore_index=True, sort=False)
    new_row.to_csv(output_path, index=False)


def run_category(args, category: str) -> dict:
    data_root = Path(args.data_root)
    training = _dataset(args.dataset, data_root, category, "train")
    testing = _dataset(
        args.dataset,
        data_root,
        category,
        "test" if args.dataset == "mvtec_ad" else "test_public",
    )
    train_subset = Subset(
        training,
        _limit_indices(training, args.max_train_images),
    )
    test_indices = _limit_indices(
        testing,
        args.max_test_images,
        stratified=True,
    )
    if len({testing.records[index].label for index in test_indices}) != 2:
        raise ValueError(
            f"{category}: selected test images must contain both normal and anomalous "
            "examples; increase --max-test-images or set it to 0."
        )
    test_subset = Subset(testing, test_indices)
    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = DiagonalGaussianResNet18(
        image_size=224,
        pretrained=not args.no_pretrained,
        device="cpu",
    )
    model.fit(
        tqdm(train_loader, desc=f"{category}: fit", unit="batch")
    )
    measured = measure_performance(
        model,
        tqdm(test_loader, desc=f"{category}: test", unit="batch"),
    )

    rng = np.random.default_rng(args.seed)
    calibration_count = min(args.calibration_images, len(test_subset))
    calibration_indices = rng.choice(
        len(test_subset), size=calibration_count, replace=False
    )
    calibration_changes = [
        test_calibration_stability(
            model,
            test_subset[int(index)]["image"],
            perturbation_type=args.perturbation,
        )
        for index in calibration_indices
    ]

    labels = measured["labels"]
    maps = measured["anomaly_maps"]
    masks = measured["masks"]
    return {
        "dataset": args.dataset,
        "category": category,
        "train_images": len(train_subset),
        "test_images": len(test_subset),
        "image_auroc": evaluate_auroc(labels, measured["scores"]),
        "pixel_auroc": pixel_auroc(maps, masks),
        "pro_auc": pixel_pro(maps, masks),
        "inference_latency_ms_mean": measured["latency_mean_ms"],
        "inference_latency_ms_p50": measured["latency_p50_ms"],
        "inference_latency_ms_p95": measured["latency_p95_ms"],
        "baseline_rss_mb": measured["baseline_rss_mb"],
        "peak_rss_mb": measured["peak_rss_mb"],
        "calibration_abs_percent_change": (
            float(np.mean(calibration_changes)) if calibration_changes else float("nan")
        ),
        "calibration_samples": len(calibration_changes),
        "perturbation": args.perturbation,
        "seed": args.seed,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("mvtec_ad", "mvtec_ad2"), default="mvtec_ad2")
    parser.add_argument("--category", default=None, help="Category name or 'all'.")
    parser.add_argument("--data-root", default="dataset")
    parser.add_argument("--max-train-images", type=int, default=100, help="0 means all.")
    parser.add_argument("--max-test-images", type=int, default=100, help="0 means all.")
    parser.add_argument("--calibration-images", type=int, default=10)
    parser.add_argument(
        "--perturbation",
        choices=("brightness", "contrast"),
        default="brightness",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--output", default="results/benchmark_report.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    if min(args.max_train_images, args.max_test_images, args.calibration_images) < 0:
        raise ValueError("Image limits must be zero (all) or positive.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least one.")
    torch.set_num_threads(max(1, args.cpu_threads))

    dataset_root = Path(args.data_root) / (
        "mvtec_anomaly_detection" if args.dataset == "mvtec_ad" else "mvtec_ad_2"
    )
    categories = list_categories(dataset_root)
    if args.category is None:
        selected_categories = ["bottle" if args.dataset == "mvtec_ad" else "can"]
    elif args.category == "all":
        selected_categories = categories
    else:
        selected_categories = [args.category]

    output_path = Path(args.output)
    for category in selected_categories:
        result = run_category(args, category)
        _append_report(result, output_path)
        print(f"Appended {args.dataset}/{category} results to {output_path}")


if __name__ == "__main__":
    main()
