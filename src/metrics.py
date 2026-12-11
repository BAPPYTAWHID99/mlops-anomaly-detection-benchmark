"""Predictive quality, inference performance, and shift-stability metrics."""

from __future__ import annotations

import os
import time
from typing import Iterable

import cv2
import numpy as np
import psutil
import torch
from sklearn.metrics import roc_auc_score

from src.data_loader import IMAGE_MEAN, IMAGE_STD


def evaluate_auroc(y_true: Iterable[int], y_scores: Iterable[float]) -> float:
    labels = np.asarray(list(y_true), dtype=np.int64)
    scores = np.asarray(list(y_scores), dtype=np.float64)
    if labels.size == 0 or labels.shape != scores.shape:
        raise ValueError("AUROC labels and scores must be equally sized and non-empty.")
    if np.unique(labels).size != 2:
        raise ValueError("AUROC requires at least one normal and one anomalous sample.")
    return float(roc_auc_score(labels, scores))


def image_auroc(labels: Iterable[int], scores: Iterable[float]) -> float:
    """Backward-compatible alias for image-level AUROC."""
    return evaluate_auroc(labels, scores)


def pixel_auroc(maps: Iterable[np.ndarray], masks: Iterable[np.ndarray]) -> float:
    score_arrays = [np.asarray(value, dtype=np.float32).ravel() for value in maps]
    mask_arrays = [np.asarray(value, dtype=np.uint8).ravel() for value in masks]
    if not score_arrays or len(score_arrays) != len(mask_arrays):
        raise ValueError("Pixel AUROC requires equally sized, non-empty map and mask lists.")
    labels = np.concatenate(mask_arrays) > 0
    if np.unique(labels).size != 2:
        raise ValueError("Pixel AUROC requires both normal and anomalous pixels.")
    return float(roc_auc_score(labels, np.concatenate(score_arrays)))


def pixel_pro(
    maps: Iterable[np.ndarray],
    masks: Iterable[np.ndarray],
    max_fpr: float = 0.3,
    thresholds: int = 100,
) -> float:
    """Compute normalized PRO-AUC from connected anomaly regions."""
    score_arrays = [np.asarray(value, dtype=np.float32) for value in maps]
    mask_arrays = [np.asarray(value, dtype=np.uint8) for value in masks]
    if not score_arrays or len(score_arrays) != len(mask_arrays):
        raise ValueError("PRO requires equally sized, non-empty map and mask lists.")
    if not 0 < max_fpr <= 1 or thresholds < 2:
        raise ValueError("max_fpr must be in (0,1] and thresholds must be at least 2.")
    if any(score.shape != mask.shape for score, mask in zip(score_arrays, mask_arrays)):
        raise ValueError("Every anomaly map must have the same shape as its ground-truth mask.")

    regions: list[tuple[int, np.ndarray]] = []
    total_negative = 0
    all_scores = []
    for score, mask in zip(score_arrays, mask_arrays):
        binary_mask = (mask > 0).astype(np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
        for component in range(1, len(stats)):
            region = labels == component
            regions.append((int(region.sum()), score[region]))
        total_negative += int((binary_mask == 0).sum())
        all_scores.append(score.ravel())
    if not regions or total_negative == 0:
        raise ValueError("PRO requires at least one anomaly region and one normal pixel.")

    scores = np.concatenate(all_scores)
    cutoffs = np.linspace(float(scores.max()), float(scores.min()), thresholds)
    fpr_values, pro_values = [], []
    for cutoff in cutoffs:
        false_positives = sum(
            int(np.logical_and(score >= cutoff, mask == 0).sum())
            for score, mask in zip(score_arrays, mask_arrays)
        )
        overlap = sum(float((region_scores >= cutoff).sum()) / area for area, region_scores in regions)
        fpr_values.append(false_positives / total_negative)
        pro_values.append(overlap / len(regions))

    fpr = np.asarray(fpr_values)
    pro = np.asarray(pro_values)
    order = np.argsort(fpr)
    fpr, pro = fpr[order], pro[order]
    keep = fpr <= max_fpr
    endpoint = np.interp(max_fpr, fpr[keep], pro[keep]) if keep.any() else 0.0
    fpr = np.append(fpr[keep], max_fpr)
    pro = np.append(pro[keep], endpoint)
    area = np.sum((pro[:-1] + pro[1:]) * np.diff(fpr) * 0.5)
    return float(area / max_fpr)


def measure_performance(model, dataloader) -> dict:
    """Measure per-image model-call latency and sampled process RSS.

    Image decoding is performed by the DataLoader outside the timed interval.
    RSS is an absolute process measurement, not incremental model-only memory.
    """
    process = psutil.Process(os.getpid())
    baseline_rss = process.memory_info().rss / (1024.0**2)
    peak_rss = baseline_rss
    latencies = []
    labels, scores, maps, masks = [], [], [], []

    for batch in dataloader:
        images = batch["image"]
        batch_labels = batch["label"]
        batch_masks = batch["mask"]
        for index, image in enumerate(images):
            start = time.perf_counter()
            score, anomaly_map = model.predict_image(image)
            latencies.append((time.perf_counter() - start) * 1000.0)
            peak_rss = max(peak_rss, process.memory_info().rss / (1024.0**2))
            labels.append(int(batch_labels[index]))
            scores.append(score)
            maps.append(anomaly_map.numpy())
            masks.append(batch_masks[index].numpy())

    if not latencies:
        raise ValueError("Cannot measure performance on an empty dataloader.")
    return {
        "labels": labels,
        "scores": scores,
        "anomaly_maps": maps,
        "masks": masks,
        "latencies_ms": latencies,
        "latency_mean_ms": float(np.mean(latencies)),
        "latency_p50_ms": float(np.percentile(latencies, 50)),
        "latency_p95_ms": float(np.percentile(latencies, 95)),
        "baseline_rss_mb": baseline_rss,
        "peak_rss_mb": peak_rss,
    }


def _perturb_normalized_image(image: torch.Tensor, perturbation_type: str) -> torch.Tensor:
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("Expected a normalized RGB tensor shaped [3,H,W].")
    if perturbation_type not in {"brightness", "contrast"}:
        raise ValueError("perturbation_type must be 'brightness' or 'contrast'.")
    mean = torch.tensor(IMAGE_MEAN, dtype=image.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGE_STD, dtype=image.dtype).view(3, 1, 1)
    rgb = ((image.cpu() * std) + mean).clamp(0, 1)
    rgb_array = np.rint(rgb.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    if perturbation_type == "brightness":
        shifted = cv2.convertScaleAbs(rgb_array, alpha=1.2, beta=0)
    else:
        shifted = np.clip(
            rgb_array.astype(np.float32) * 1.2 - 25.5, 0, 255
        ).astype(np.uint8)
    shifted_float = shifted.astype(np.float32) / 255.0
    shifted_tensor = torch.from_numpy(shifted_float).permute(2, 0, 1)
    return (shifted_tensor - mean) / std


def test_calibration_stability(
    model,
    image: torch.Tensor,
    perturbation_type: str = "brightness",
) -> float:
    """Return absolute percentage score change after a 20% image perturbation."""
    original_score, _ = model.predict_image(image)
    shifted_image = _perturb_normalized_image(image, perturbation_type)
    shifted_score, _ = model.predict_image(shifted_image)
    denominator = max(abs(original_score), np.finfo(np.float64).eps)
    return float(abs(shifted_score - original_score) / denominator * 100.0)
