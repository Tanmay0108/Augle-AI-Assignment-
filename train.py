"""Train a small custom CNN detector on the project's COCO PCB dataset."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Subset

from dataset import CustomCocoDataset, build_dataloader, set_seed

RANDOM_SEED: int = 42
DEFAULT_COCO_PATH = Path("outputs/annotations.json")
DEFAULT_IMAGE_DIR = Path("data/images")
DEFAULT_RUNS_DIR = Path("outputs/runs/pcb_detector")
DEFAULT_METRICS_PATH = Path("outputs/metrics.jsonl")
DEFAULT_IMAGE_SIZE = 512
DEFAULT_EPOCHS = 10
DEFAULT_BATCH_SIZE = 4


def get_device() -> torch.device:
    """Return CPU, as required for this project."""
    return torch.device("cpu")


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions with an identity or projected skip connection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply the block and add its skip path."""
        residual = self.skip(inputs)
        outputs = F.relu(self.bn1(self.conv1(inputs)), inplace=True)
        outputs = self.bn2(self.conv2(outputs))
        return F.relu(outputs + residual, inplace=True)


class CustomCNN(nn.Module):
    """Small anchor-free object detector built without a pretrained backbone.

    The output is a dense map at stride 8. Each grid cell predicts objectness,
    class logits, and normalized center/width/height values for one box.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 3,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        self.num_classes = num_classes
        self.output_stride = 8
        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels,
                base_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )
        self.stage1 = ResidualBlock(base_channels, base_channels)
        self.stage2 = ResidualBlock(base_channels, base_channels * 2, stride=2)
        self.stage3 = ResidualBlock(
            base_channels * 2, base_channels * 3, stride=2
        )
        self.head = nn.Conv2d(
            base_channels * 3,
            1 + num_classes + 4,
            kernel_size=1,
        )
        nn.init.constant_(self.head.bias[0], -4.0)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return dense prediction maps with shape (B, 1+C+4, H/8, W/8)."""
        features = self.stem(inputs)
        features = self.stage1(features)
        features = self.stage2(features)
        features = self.stage3(features)
        return self.head(features)


def _build_dense_targets(
    predictions: torch.Tensor,
    targets: Sequence[dict[str, torch.Tensor]],
    num_classes: int,
    image_size: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign each target box to a nearby free cell in the prediction grid."""
    batch_size, _, grid_h, grid_w = predictions.shape
    image_h, image_w = image_size
    device = predictions.device
    objectness = torch.zeros(
        (batch_size, grid_h, grid_w), device=device, dtype=torch.float32
    )
    class_targets = torch.full(
        (batch_size, grid_h, grid_w),
        -1,
        device=device,
        dtype=torch.long,
    )
    box_targets = torch.zeros(
        (batch_size, 4, grid_h, grid_w),
        device=device,
        dtype=torch.float32,
    )
    grid_y, grid_x = torch.meshgrid(
        torch.arange(grid_h, device=device),
        torch.arange(grid_w, device=device),
        indexing="ij",
    )

    for batch_index, target in enumerate(targets):
        boxes = target["boxes"].to(device=device, dtype=torch.float32)
        labels = target["labels"].to(device=device, dtype=torch.long)
        for box, label in zip(boxes, labels):
            x1, y1, x2, y2 = box
            center_x = ((x1 + x2) / 2.0).clamp(0, image_w - 1)
            center_y = ((y1 + y2) / 2.0).clamp(0, image_h - 1)
            preferred_x = min(
                grid_w - 1,
                max(0, int(float(center_x) / image_w * grid_w)),
            )
            preferred_y = min(
                grid_h - 1,
                max(0, int(float(center_y) / image_h * grid_h)),
            )
            available = objectness[batch_index] == 0
            distances = (
                (grid_x - preferred_x).float().square()
                + (grid_y - preferred_y).float().square()
            )
            distances = distances.masked_fill(~available, float("inf"))
            flat_index = int(distances.argmin())
            cell_y = flat_index // grid_w
            cell_x = flat_index % grid_w
            if not 0 <= int(label) < num_classes:
                raise ValueError(f"Class label out of range: {int(label)}")

            objectness[batch_index, cell_y, cell_x] = 1.0
            class_targets[batch_index, cell_y, cell_x] = label
            box_targets[batch_index, :, cell_y, cell_x] = torch.stack(
                (
                    center_x / image_w,
                    center_y / image_h,
                    (x2 - x1).clamp(min=0) / image_w,
                    (y2 - y1).clamp(min=0) / image_h,
                )
            )
    return objectness, class_targets, box_targets


class CustomLoss(nn.Module):
    """Focal objectness, weighted class loss, and box-regression loss."""

    def __init__(
        self,
        num_classes: int,
        class_weights: torch.Tensor | None = None,
        box_loss_weight: float = 5.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.box_loss_weight = box_loss_weight
        self.register_buffer("class_weights", class_weights)

    def forward(
        self,
        predictions: torch.Tensor,
        targets: Sequence[dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        """Compute a scalar loss from detector maps and variable-size targets."""
        image_h = int(targets[0]["size"][0])
        image_w = int(targets[0]["size"][1])
        object_targets, class_targets, box_targets = _build_dense_targets(
            predictions,
            targets,
            self.num_classes,
            (image_h, image_w),
        )
        object_logits = predictions[:, 0]
        positive = object_targets.bool()
        bce = F.binary_cross_entropy_with_logits(
            object_logits, object_targets, reduction="none"
        )
        probabilities = object_logits.sigmoid()
        pt = torch.where(positive, probabilities, 1.0 - probabilities)
        alpha = torch.where(positive, 0.25, 0.75)
        focal = alpha * (1.0 - pt).pow(2.0) * bce
        positive_loss = focal[positive].mean() if positive.any() else bce.sum() * 0
        negative_loss = focal[~positive].mean() if (~positive).any() else bce.sum() * 0
        object_loss = positive_loss + negative_loss

        class_logits = predictions[:, 1 : 1 + self.num_classes]
        box_logits = predictions[:, 1 + self.num_classes :]
        if positive.any():
            positive_class_logits = class_logits.permute(0, 2, 3, 1)[positive]
            positive_classes = class_targets[positive]
            class_loss = F.cross_entropy(
                positive_class_logits,
                positive_classes,
                weight=self.class_weights,
            )
            positive_box_logits = box_logits.permute(0, 2, 3, 1)[positive]
            positive_box_targets = box_targets.permute(0, 2, 3, 1)[positive]
            box_loss = F.smooth_l1_loss(
                positive_box_logits.sigmoid(), positive_box_targets
            )
        else:
            class_loss = class_logits.sum() * 0
            box_loss = box_logits.sum() * 0
        return object_loss + class_loss + self.box_loss_weight * box_loss


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader[Any],
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
) -> float:
    """Run one manual training epoch and return mean batch loss."""
    model.train()
    total_loss = 0.0
    total_images = 0
    for images, targets in dataloader:
        images = images.to(device)
        optimizer.zero_grad(set_to_none=True)
        predictions = model(images)
        loss = criterion(predictions, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("Training loss became non-finite")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        count = int(images.shape[0])
        total_loss += float(loss.detach()) * count
        total_images += count
    return total_loss / max(total_images, 1)


def _box_iou(box: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Compute IoU between one xyxy box and a group of xyxy boxes."""
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.float32)
    top_left = torch.maximum(box[:2], boxes[:, :2])
    bottom_right = torch.minimum(box[2:], boxes[:, 2:])
    intersection_size = (bottom_right - top_left).clamp(min=0)
    intersection = intersection_size[:, 0] * intersection_size[:, 1]
    box_area = (box[2] - box[0]).clamp(min=0) * (box[3] - box[1]).clamp(
        min=0
    )
    boxes_area = (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (
        boxes[:, 3] - boxes[:, 1]
    ).clamp(min=0)
    return intersection / (box_area + boxes_area - intersection).clamp(min=1e-6)


def _nms_indices(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_threshold: float,
    max_detections: int,
) -> list[int]:
    """Small pure-PyTorch NMS implementation for CPU inference and metrics."""
    order = scores.argsort(descending=True)
    kept: list[int] = []
    while order.numel() and len(kept) < max_detections:
        current = int(order[0])
        kept.append(current)
        if order.numel() == 1:
            break
        remaining = order[1:]
        overlaps = _box_iou(boxes[current], boxes[remaining])
        order = remaining[overlaps <= iou_threshold]
    return kept


def decode_predictions(
    predictions: torch.Tensor,
    image_size: tuple[int, int],
    score_threshold: float = 0.25,
    iou_threshold: float = 0.5,
    max_detections: int = 100,
) -> list[list[dict[str, Any]]]:
    """Decode dense outputs, threshold scores, and suppress duplicate boxes."""
    image_h, image_w = image_size
    num_classes = predictions.shape[1] - 5
    decoded: list[list[dict[str, Any]]] = []
    for batch_index in range(predictions.shape[0]):
        row = predictions[batch_index]
        object_scores = row[0].sigmoid()
        class_probabilities = row[1 : 1 + num_classes].softmax(dim=0)
        class_scores, labels = class_probabilities.max(dim=0)
        scores = object_scores * class_scores
        selected = scores >= score_threshold
        if not selected.any():
            decoded.append([])
            continue
        box_values = row[1 + num_classes :].sigmoid().permute(1, 2, 0)
        selected_boxes = box_values[selected]
        centers_x = selected_boxes[:, 0] * image_w
        centers_y = selected_boxes[:, 1] * image_h
        widths = selected_boxes[:, 2] * image_w
        heights = selected_boxes[:, 3] * image_h
        boxes = torch.stack(
            (
                centers_x - widths / 2,
                centers_y - heights / 2,
                centers_x + widths / 2,
                centers_y + heights / 2,
            ),
            dim=1,
        )
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, image_w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, image_h)
        selected_scores = scores[selected]
        selected_labels = labels[selected]

        kept: list[int] = []
        for class_id in selected_labels.unique().tolist():
            class_indexes = torch.where(selected_labels == class_id)[0]
            local_kept = _nms_indices(
                boxes[class_indexes],
                selected_scores[class_indexes],
                iou_threshold,
                max_detections,
            )
            kept.extend(int(class_indexes[index]) for index in local_kept)
        kept.sort(key=lambda index: float(selected_scores[index]), reverse=True)
        kept = kept[:max_detections]
        decoded.append(
            [
                {
                    "box": boxes[index].detach().cpu(),
                    "label": int(selected_labels[index]),
                    "score": float(selected_scores[index]),
                }
                for index in kept
            ]
        )
    return decoded


def _count_matches(
    predictions: list[dict[str, Any]],
    target: dict[str, torch.Tensor],
    iou_threshold: float,
) -> tuple[int, int, int]:
    """Count greedy class-aware true positives, false positives, and misses."""
    target_boxes = target["boxes"].detach().cpu()
    target_labels = target["labels"].detach().cpu()
    matched: set[int] = set()
    true_positives = 0
    false_positives = 0
    for prediction in predictions:
        matching_indexes = [
            index
            for index, label in enumerate(target_labels.tolist())
            if label == prediction["label"] and index not in matched
        ]
        if not matching_indexes:
            false_positives += 1
            continue
        indexes = torch.tensor(matching_indexes, dtype=torch.long)
        overlaps = _box_iou(
            prediction["box"], target_boxes.index_select(0, indexes)
        )
        best_position = int(overlaps.argmax())
        if float(overlaps[best_position]) >= iou_threshold:
            matched.add(matching_indexes[best_position])
            true_positives += 1
        else:
            false_positives += 1
    false_negatives = len(target_boxes) - len(matched)
    return true_positives, false_positives, false_negatives


def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate loss and detection precision/recall/F1 without gradients."""
    model.eval()
    total_loss = 0.0
    total_images = 0
    true_positives = false_positives = false_negatives = 0
    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            predictions = model(images)
            loss = criterion(predictions, targets)
            count = int(images.shape[0])
            total_loss += float(loss) * count
            total_images += count
            image_size = (int(images.shape[-2]), int(images.shape[-1]))
            detections = decode_predictions(predictions, image_size)
            for detected, target in zip(detections, targets):
                tp, fp, fn = _count_matches(detected, target, 0.5)
                true_positives += tp
                false_positives += fp
                false_negatives += fn

    precision = true_positives / max(true_positives + false_positives, 1)
    recall = true_positives / max(true_positives + false_negatives, 1)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "val_loss": total_loss / max(total_images, 1),
        "val_precision": precision,
        "val_recall": recall,
        "val_f1": f1,
    }


def build_scheduler(
    optimizer: Optimizer,
    epochs: int,
) -> ReduceLROnPlateau:
    """Reduce learning rate when validation loss stops improving."""
    return ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=max(1, min(2, epochs // 4)),
        min_lr=1e-5,
    )


def check_early_stopping(
    val_loss: float,
    best_loss: float,
    epochs_without_improvement: int,
    patience: int = 5,
    min_delta: float = 1e-3,
) -> tuple[float, int, bool]:
    """Track validation-loss improvement and signal when patience is reached."""
    if math.isfinite(val_loss) and val_loss < best_loss - min_delta:
        return val_loss, 0, False
    misses = epochs_without_improvement + 1
    return best_loss, misses, misses >= patience


def log_epoch_artifacts(
    writer: Any,
    epoch: int,
    metrics: dict[str, float],
    sample_batch: torch.Tensor | None = None,
    sample_targets: Sequence[dict[str, torch.Tensor]] | None = None,
) -> None:
    """Log scalar metrics and augmented training images to TensorBoard."""
    for name, value in metrics.items():
        writer.add_scalar(name, value, epoch)
    if sample_batch is None:
        return

    logged_images: list[torch.Tensor] = []
    batch = sample_batch.detach().cpu().clamp(0.0, 1.0)
    for index, image_tensor in enumerate(batch[:4]):
        image = (
            image_tensor.permute(1, 2, 0).numpy() * 255.0
        ).round().astype(np.uint8)
        if sample_targets is not None and index < len(sample_targets):
            for box in sample_targets[index]["boxes"].detach().cpu().numpy():
                x1, y1, x2, y2 = (int(round(value)) for value in box)
                cv2.rectangle(image, (x1, y1), (x2, y2), (40, 230, 120), 2)
        logged_images.append(
            torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)
        )
    if logged_images:
        writer.add_images(
            "samples/augmented_with_boxes",
            torch.stack(logged_images),
            epoch,
        )


def _train_epoch_with_samples(
    model: nn.Module,
    dataloader: DataLoader[Any],
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
) -> tuple[float, torch.Tensor | None, list[dict[str, torch.Tensor]] | None]:
    """Train for one epoch and retain one augmented batch for logging."""
    model.train()
    total_loss = 0.0
    total_images = 0
    sample_batch: torch.Tensor | None = None
    sample_targets: list[dict[str, torch.Tensor]] | None = None
    for images, targets in dataloader:
        if sample_batch is None:
            sample_batch = images[:4].detach().cpu()
            sample_targets = [
                {
                    key: value.detach().cpu()
                    for key, value in target.items()
                }
                for target in targets[:4]
            ]
        images = images.to(device)
        optimizer.zero_grad(set_to_none=True)
        predictions = model(images)
        loss = criterion(predictions, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("Training loss became non-finite")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        count = int(images.shape[0])
        total_loss += float(loss.detach()) * count
        total_images += count
    return total_loss / max(total_images, 1), sample_batch, sample_targets


def _class_weights(
    dataset: CustomCocoDataset,
    train_indexes: Sequence[int],
) -> torch.Tensor:
    """Create gently inverse-frequency class weights from training images."""
    counts = torch.zeros(len(dataset.category_ids), dtype=torch.float32)
    for index in train_indexes:
        image_id = dataset.image_ids[index]
        for annotation in dataset.annotations_by_image[image_id]:
            label = dataset.category_to_label[int(annotation["category_id"])]
            counts[label] += 1
    counts = counts.clamp(min=1.0)
    weights = counts.sum() / (len(counts) * counts)
    weights = weights.sqrt()
    weights = weights / weights.mean().clamp(min=1e-6)
    return weights.clamp(max=3.0)


def run_training(
    annotation_path: Path = DEFAULT_COCO_PATH,
    images_dir: Path = DEFAULT_IMAGE_DIR,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    image_size: int = DEFAULT_IMAGE_SIZE,
    patience: int = 5,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    max_samples: int | None = None,
    num_workers: int = 0,
) -> dict[str, Any]:
    """Run train/validation, TensorBoard logging, checkpoints, and JSONL logs."""
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if patience <= 0:
        raise ValueError("patience must be positive")
    if image_size < 64:
        raise ValueError("image_size must be at least 64 pixels")
    set_seed(RANDOM_SEED)
    device = get_device()
    target_size = (image_size, image_size)
    base_dataset = CustomCocoDataset(
        images_dir=images_dir,
        annotation_path=annotation_path,
        target_size=target_size,
        augment=False,
        max_samples=max_samples,
    )
    if len(base_dataset) < 2:
        raise ValueError("At least two images are required for train/validation")

    generator = torch.Generator().manual_seed(RANDOM_SEED)
    indexes = torch.randperm(len(base_dataset), generator=generator).tolist()
    validation_count = max(1, int(round(len(indexes) * 0.2)))
    validation_count = min(validation_count, len(indexes) - 1)
    validation_indexes = indexes[:validation_count]
    train_indexes = indexes[validation_count:]

    train_dataset = CustomCocoDataset(
        images_dir=images_dir,
        annotation_path=annotation_path,
        target_size=target_size,
        augment=True,
        max_samples=max_samples,
    )
    validation_dataset = CustomCocoDataset(
        images_dir=images_dir,
        annotation_path=annotation_path,
        target_size=target_size,
        augment=False,
        max_samples=max_samples,
    )
    train_loader = build_dataloader(
        Subset(train_dataset, train_indexes),
        batch_size=batch_size,
        shuffle=True,
        seed=RANDOM_SEED,
        num_workers=num_workers,
    )
    validation_loader = build_dataloader(
        Subset(validation_dataset, validation_indexes),
        batch_size=batch_size,
        shuffle=False,
        seed=RANDOM_SEED,
        num_workers=num_workers,
    )

    num_classes = len(base_dataset.category_ids)
    model = CustomCNN(num_classes=num_classes).to(device)
    criterion = CustomLoss(
        num_classes=num_classes,
        class_weights=_class_weights(base_dataset, train_indexes).to(device),
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = build_scheduler(optimizer, epochs)

    runs_path = Path(runs_dir)
    metrics_file = Path(metrics_path)
    runs_path.mkdir(parents=True, exist_ok=True)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    best_checkpoint = runs_path / "best_model.pt"
    last_checkpoint = runs_path / "last_model.pt"
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as error:
        raise ImportError(
            "TensorBoard is required; install it with `pip install tensorboard`."
        ) from error

    writer = SummaryWriter(log_dir=str(runs_path / "tensorboard"))
    best_loss = float("inf")
    epochs_without_improvement = 0
    completed_epochs = 0
    try:
        with metrics_file.open("w", encoding="utf-8") as metrics_handle:
            for epoch_index in range(epochs):
                epoch = epoch_index + 1
                train_loss, sample_batch, sample_targets = (
                    _train_epoch_with_samples(
                        model,
                        train_loader,
                        criterion,
                        optimizer,
                        device,
                    )
                )
                validation = validate_one_epoch(
                    model,
                    validation_loader,
                    criterion,
                    device,
                )
                scheduler.step(validation["val_loss"])
                learning_rate = float(optimizer.param_groups[0]["lr"])
                epoch_metrics = {
                    "epoch": float(epoch),
                    "train_loss": train_loss,
                    "val_loss": validation["val_loss"],
                    "val_f1": validation["val_f1"],
                    "val_precision": validation["val_precision"],
                    "val_recall": validation["val_recall"],
                    "lr": learning_rate,
                }
                metrics_handle.write(json.dumps(epoch_metrics) + "\n")
                metrics_handle.flush()
                log_epoch_artifacts(
                    writer,
                    epoch,
                    {
                        "loss/train": train_loss,
                        "loss/validation": validation["val_loss"],
                        "detection/f1_at_iou_0_5": validation["val_f1"],
                        "detection/precision_at_iou_0_5": validation[
                            "val_precision"
                        ],
                        "detection/recall_at_iou_0_5": validation[
                            "val_recall"
                        ],
                        "learning_rate": learning_rate,
                    },
                    sample_batch,
                    sample_targets,
                )
                writer.flush()
                completed_epochs = epoch

                previous_best = best_loss
                best_loss, epochs_without_improvement, should_stop = (
                    check_early_stopping(
                        validation["val_loss"],
                        best_loss,
                        epochs_without_improvement,
                        patience=patience,
                    )
                )
                checkpoint = {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "num_classes": num_classes,
                    "category_ids": base_dataset.category_ids,
                    "category_names": base_dataset.categories,
                    "image_size": image_size,
                    "val_loss": validation["val_loss"],
                    "val_f1": validation["val_f1"],
                }
                if best_loss < previous_best:
                    torch.save(checkpoint, best_checkpoint)
                torch.save(checkpoint, last_checkpoint)
                print(
                    f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} "
                    f"val_loss={validation['val_loss']:.4f} "
                    f"val_f1={validation['val_f1']:.4f} "
                    f"lr={learning_rate:.6g}"
                )
                if should_stop:
                    print(f"Early stopping after epoch {epoch}.")
                    break
    finally:
        writer.close()

    return {
        "epochs_completed": completed_epochs,
        "best_checkpoint": str(best_checkpoint),
        "last_checkpoint": str(last_checkpoint),
        "metrics_path": str(metrics_file),
        "tensorboard_dir": str(runs_path / "tensorboard"),
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line training options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", type=Path, default=DEFAULT_COCO_PATH)
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Use only the first N images for a quick smoke run.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point for CPU training."""
    args = parse_args()
    result = run_training(
        annotation_path=args.coco,
        images_dir=args.images,
        runs_dir=args.runs_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        patience=args.patience,
        metrics_path=args.metrics,
        max_samples=args.limit,
        num_workers=args.workers,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
