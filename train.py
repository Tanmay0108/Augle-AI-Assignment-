"""Phase 2: Custom CNN, manual PyTorch training loop, and tracking.

Skeleton module for a lightweight custom CNN trained from scratch on CPU,
including custom loss, LR scheduler, early stopping, and experiment logging.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

RANDOM_SEED: int = 42


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds for reproducible weight init and training."""
    random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    """Return the execution device (CPU-only target for this assignment)."""
    return torch.device("cpu")


class CustomCNN(nn.Module):
    """Lightweight custom CNN built from scratch (no pretrained backbones)."""

    def __init__(self, in_channels: int = 3, num_classes: int = 1) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute forward pass logits/predictions."""
        raise NotImplementedError("CustomCNN forward not implemented yet.")


class CustomLoss(nn.Module):
    """Custom objective function tailored to the chosen vision task."""

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        predictions: torch.Tensor,
        targets: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Compute scalar training loss."""
        raise NotImplementedError("CustomLoss forward not implemented yet.")


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader[Any],
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
) -> float:
    """Run a single training epoch and return mean loss."""
    raise NotImplementedError("Training epoch loop not implemented yet.")


def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate model in eval mode with ``torch.no_grad()``."""
    raise NotImplementedError("Validation epoch loop not implemented yet.")


def build_scheduler(
    optimizer: Optimizer,
    epochs: int,
) -> LRScheduler:
    """Create a learning-rate scheduler for the training loop."""
    raise NotImplementedError("LR scheduler setup not implemented yet.")


def check_early_stopping(
    val_loss: float,
    best_loss: float,
    epochs_without_improvement: int,
    patience: int = 5,
) -> tuple[float, int, bool]:
    """Update best validation loss and report whether to stop training."""
    raise NotImplementedError("Early stopping check not implemented yet.")


def log_epoch_artifacts(
    writer: Any,
    epoch: int,
    metrics: dict[str, float],
    sample_batch: torch.Tensor | None = None,
) -> None:
    """Log scalar curves and augmented sample images to TensorBoard/W&B."""
    raise NotImplementedError("Experiment logging not implemented yet.")


def run_training(
    annotation_path: Path,
    images_dir: Path,
    runs_dir: Path,
    epochs: int = 10,
) -> None:
    """Coordinate dataset loading, model setup, scheduler, and training."""
    raise NotImplementedError("Training orchestration not implemented yet.")


def main() -> None:
    """Entry point for Phase 2 model training."""
    set_seed(RANDOM_SEED)
    _ = get_device()


if __name__ == "__main__":
    main()
