"""Phase 1.4 & 2.1: Custom PyTorch Dataset and OpenCV preprocessing pipeline.

Skeleton module for COCO JSON parsing and geometrically consistent OpenCV
transformations (resizing, normalization, affine augmentations).
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch.utils.data import DataLoader, Dataset

if TYPE_CHECKING:
    import numpy as np

RANDOM_SEED: int = 42


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds for deterministic preprocessing and data loading."""
    random.seed(seed)
    torch.manual_seed(seed)


def load_coco_annotations(
    annotation_path: Path,
) -> tuple[
    dict[int, dict[str, Any]],
    dict[int, list[dict[str, Any]]],
    dict[int, str],
]:
    """Parse COCO JSON into image metadata, annotations, and categories."""
    raise NotImplementedError("COCO annotation loader not implemented yet.")


def resize_sample(
    image: np.ndarray,
    boxes: np.ndarray,
    masks: np.ndarray | None,
    target_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Resize image and scale bounding boxes/masks to ``target_size``."""
    raise NotImplementedError("OpenCV resize pipeline not implemented yet.")


def apply_affine_transform(
    image: np.ndarray,
    boxes: np.ndarray,
    masks: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Apply affine augmentation while keeping boxes/masks aligned."""
    raise NotImplementedError("Affine augmentation not implemented yet.")


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Normalize pixel values for lightweight CPU training."""
    raise NotImplementedError("Image normalization not implemented yet.")


class CustomCocoDataset(Dataset[tuple[torch.Tensor, dict[str, torch.Tensor]]]):
    """Custom PyTorch Dataset for COCO JSON and OpenCV transforms."""

    def __init__(
        self,
        images_dir: Path,
        annotation_path: Path,
        target_size: tuple[int, int] = (224, 224),
        augment: bool = False,
    ) -> None:
        self.images_dir = images_dir
        self.annotation_path = annotation_path
        self.target_size = target_size
        self.augment = augment

    def __len__(self) -> int:
        raise NotImplementedError("Dataset length not implemented yet.")

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        raise NotImplementedError("Dataset indexing not implemented yet.")


def build_dataloader(
    dataset: CustomCocoDataset,
    batch_size: int = 8,
    shuffle: bool = True,
    seed: int = RANDOM_SEED,
) -> DataLoader[tuple[torch.Tensor, dict[str, torch.Tensor]]]:
    """Create a reproducible CPU-friendly PyTorch DataLoader."""
    raise NotImplementedError("DataLoader builder not implemented yet.")
