"""CPU-friendly ResNet-18 features and streaming Gaussian anomaly statistics."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18


class DiagonalGaussianResNet18:
    """PaDiM-inspired diagonal Gaussian model over frozen ResNet features.

    Welford updates retain only per-location mean and second moment, rather than
    all training features. This keeps memory use independent of dataset size.
    """

    def __init__(
        self,
        image_size: int = 224,
        pretrained: bool = True,
        device: str = "cpu",
        variance_floor: float = 1e-4,
    ):
        self.image_size = image_size
        self.device = torch.device(device)
        self.variance_floor = variance_floor
        if self.device.type != "cpu":
            raise ValueError("This benchmark implementation is restricted to CPU.")
        if variance_floor <= 0:
            raise ValueError("variance_floor must be positive.")
        network = resnet18(
            weights=ResNet18_Weights.DEFAULT if pretrained else None
        )
        self.stem = nn.Sequential(
            network.conv1, network.bn1, network.relu, network.maxpool
        ).to(self.device).eval()
        self.layer1 = network.layer1.to(self.device).eval()
        self.layer2 = network.layer2.to(self.device).eval()
        self.layer3 = network.layer3.to(self.device).eval()
        for module in (self.stem, self.layer1, self.layer2, self.layer3):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        self.mean: Optional[Tensor] = None
        self.std: Optional[Tensor] = None
        self.fit_count = 0

    @torch.inference_mode()
    def _features(self, images: Tensor) -> Tensor:
        if images.ndim == 3:
            images = images.unsqueeze(0)
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected normalized RGB tensors shaped [N,3,H,W].")
        value = images.to(self.device, dtype=torch.float32)
        value = self.stem(value)
        feature1 = self.layer1(value)
        feature2 = self.layer2(feature1)
        feature3 = self.layer3(feature2)
        target_size = feature3.shape[-2:]
        feature1 = F.adaptive_avg_pool2d(feature1, target_size)
        feature2 = F.adaptive_avg_pool2d(feature2, target_size)
        return torch.cat((feature1, feature2, feature3), dim=1)

    @staticmethod
    def _images_from_batch(batch) -> Tensor:
        images = batch["image"] if isinstance(batch, dict) else batch
        if not isinstance(images, Tensor):
            raise TypeError("Each loader batch must contain an 'image' tensor.")
        if images.ndim == 3:
            images = images.unsqueeze(0)
        return images

    @torch.inference_mode()
    def fit(self, train_loader: Iterable) -> "DiagonalGaussianResNet18":
        mean: Optional[Tensor] = None
        m2: Optional[Tensor] = None
        count = 0
        # Welford updates avoid an O(N) feature bank in constrained CPU memory.
        for batch in train_loader:
            features = self._features(self._images_from_batch(batch))
            for feature in features:
                count += 1
                if mean is None:
                    mean = feature.clone()
                    m2 = torch.zeros_like(feature)
                else:
                    delta = feature - mean
                    mean.add_(delta / count)
                    m2.add_(delta * (feature - mean))
            del features
        if count == 0 or mean is None or m2 is None:
            raise ValueError("fit() requires at least one normal training image.")
        self.mean = mean
        self.std = (m2 / count).clamp_min(self.variance_floor).sqrt()
        self.fit_count = count
        return self

    @torch.inference_mode()
    def predict_image(self, image: Tensor) -> tuple[float, Tensor]:
        if self.mean is None or self.std is None:
            raise RuntimeError("Model is not fitted; call fit(train_loader) first.")
        features = self._features(image)
        if features.shape[0] != 1:
            raise ValueError("predict_image expects exactly one image.")
        anomaly_map = (((features[0] - self.mean) / self.std).square()).mean(dim=0)
        anomaly_map = F.interpolate(
            anomaly_map[None, None],
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        top_count = max(1, int(anomaly_map.numel() * 0.01))
        score = torch.topk(anomaly_map.flatten(), top_count).values.mean().item()
        return score, anomaly_map.cpu()

    @torch.inference_mode()
    def predict(self, test_loader: DataLoader) -> list[dict]:
        """Return image scores and maps, preserving test labels and paths."""
        predictions = []
        for batch in test_loader:
            images = self._images_from_batch(batch)
            labels = batch.get("label") if isinstance(batch, dict) else None
            paths = batch.get("path") if isinstance(batch, dict) else None
            for index, image in enumerate(images):
                score, anomaly_map = self.predict_image(image)
                predictions.append(
                    {
                        "score": score,
                        "anomaly_map": anomaly_map,
                        "label": None if labels is None else int(labels[index]),
                        "path": None if paths is None else paths[index],
                    }
                )
        return predictions
