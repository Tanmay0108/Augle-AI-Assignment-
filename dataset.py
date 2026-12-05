"""COCO Dataset and box-aware OpenCV preprocessing for PCB detection."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

RANDOM_SEED: int = 42
DEFAULT_TARGET_SIZE: tuple[int, int] = (512, 512)


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _box_array(boxes: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    """Convert xyxy boxes to a float32 array with a stable empty shape."""
    array = np.asarray(boxes, dtype=np.float32)
    if array.size == 0:
        return np.empty((0, 4), dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 4:
        raise ValueError("boxes must have shape (N, 4) in xyxy format")
    return array.copy()


def _resize_masks(
    masks: np.ndarray | None,
    resized_size: tuple[int, int],
    padding: tuple[int, int, int, int],
    target_size: tuple[int, int],
) -> np.ndarray | None:
    """Resize and pad masks with nearest-neighbour interpolation."""
    if masks is None:
        return None
    target_h, target_w = target_size
    resized_w, resized_h = resized_size
    left, top, right, bottom = padding
    mask_array = np.asarray(masks)
    is_single = mask_array.ndim == 2
    if is_single:
        mask_array = mask_array[None, ...]
    if mask_array.ndim != 3:
        raise ValueError("masks must have shape (H, W) or (N, H, W)")

    transformed: list[np.ndarray] = []
    for mask in mask_array:
        resized = cv2.resize(
            mask.astype(np.uint8),
            (resized_w, resized_h),
            interpolation=cv2.INTER_NEAREST,
        )
        canvas = np.zeros((target_h, target_w), dtype=np.uint8)
        canvas[top : target_h - bottom, left : target_w - right] = resized
        transformed.append(canvas.astype(mask.dtype, copy=False))
    result = np.stack(transformed) if transformed else np.empty(
        (0, target_h, target_w), dtype=mask_array.dtype
    )
    return result[0] if is_single else result


def resize_sample(
    image: np.ndarray,
    boxes: np.ndarray,
    masks: np.ndarray | None,
    target_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Letterbox an RGB image and scale xyxy boxes and masks with it.

    ``target_size`` is ``(height, width)``. Letterboxing preserves the input
    aspect ratio and fills the remaining pixels with a neutral gray value.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be an HWC, three-channel RGB array")
    target_h, target_w = target_size
    if target_h <= 0 or target_w <= 0:
        raise ValueError("target_size values must be positive")

    image_h, image_w = image.shape[:2]
    scale = min(target_w / image_w, target_h / image_h)
    resized_w = max(1, min(target_w, int(round(image_w * scale))))
    resized_h = max(1, min(target_h, int(round(image_h * scale))))
    resized = cv2.resize(
        image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR
    )
    left = (target_w - resized_w) // 2
    top = (target_h - resized_h) // 2
    right = target_w - resized_w - left
    bottom = target_h - resized_h - top
    canvas = np.full((target_h, target_w, 3), 114, dtype=image.dtype)
    canvas[top : target_h - bottom, left : target_w - right] = resized

    transformed_boxes = _box_array(boxes)
    if len(transformed_boxes):
        scale_x = resized_w / image_w
        scale_y = resized_h / image_h
        transformed_boxes[:, [0, 2]] = (
            transformed_boxes[:, [0, 2]] * scale_x + left
        )
        transformed_boxes[:, [1, 3]] = (
            transformed_boxes[:, [1, 3]] * scale_y + top
        )
        transformed_boxes[:, [0, 2]] = np.clip(
            transformed_boxes[:, [0, 2]], 0, target_w
        )
        transformed_boxes[:, [1, 3]] = np.clip(
            transformed_boxes[:, [1, 3]], 0, target_h
        )

    transformed_masks = _resize_masks(
        masks,
        (resized_w, resized_h),
        (left, top, right, bottom),
        target_size,
    )
    return canvas, transformed_boxes, transformed_masks


def _transform_boxes(
    boxes: np.ndarray,
    matrix: np.ndarray,
    image_w: int,
    image_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform all four box corners, clip them, and return a keep mask."""
    box_array = _box_array(boxes)
    if not len(box_array):
        return box_array, np.zeros((0,), dtype=bool)
    x1, y1, x2, y2 = box_array.T
    corners = np.stack(
        (
            np.stack((x1, y1), axis=1),
            np.stack((x2, y1), axis=1),
            np.stack((x2, y2), axis=1),
            np.stack((x1, y2), axis=1),
        ),
        axis=1,
    )
    homogeneous = np.concatenate(
        (corners, np.ones((*corners.shape[:2], 1), dtype=np.float32)),
        axis=2,
    )
    transformed = homogeneous @ matrix.astype(np.float32).T
    new_boxes = np.stack(
        (
            transformed[:, :, 0].min(axis=1),
            transformed[:, :, 1].min(axis=1),
            transformed[:, :, 0].max(axis=1),
            transformed[:, :, 1].max(axis=1),
        ),
        axis=1,
    )
    new_boxes[:, [0, 2]] = np.clip(new_boxes[:, [0, 2]], 0, image_w)
    new_boxes[:, [1, 3]] = np.clip(new_boxes[:, [1, 3]], 0, image_h)
    widths = new_boxes[:, 2] - new_boxes[:, 0]
    heights = new_boxes[:, 3] - new_boxes[:, 1]
    keep = (widths >= 2.0) & (heights >= 2.0)
    return new_boxes[keep].astype(np.float32), keep


def _apply_affine_transform_with_keep(
    image: np.ndarray,
    boxes: np.ndarray,
    masks: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Apply a modest random affine transform and report retained boxes."""
    image_h, image_w = image.shape[:2]
    angle = random.uniform(-10.0, 10.0)
    scale = random.uniform(0.90, 1.10)
    shift_x = random.uniform(-0.05, 0.05) * image_w
    shift_y = random.uniform(-0.05, 0.05) * image_h
    matrix = cv2.getRotationMatrix2D(
        (image_w / 2.0, image_h / 2.0), angle, scale
    ).astype(np.float32)
    matrix[0, 2] += shift_x
    matrix[1, 2] += shift_y
    transformed_image = cv2.warpAffine(
        image,
        matrix,
        (image_w, image_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )
    transformed_boxes, keep = _transform_boxes(
        boxes, matrix, image_w, image_h
    )

    transformed_masks: np.ndarray | None = None
    if masks is not None:
        mask_array = np.asarray(masks)
        is_single = mask_array.ndim == 2
        if is_single:
            mask_array = mask_array[None, ...]
        if mask_array.ndim != 3:
            raise ValueError("masks must have shape (H, W) or (N, H, W)")
        warped = [
            cv2.warpAffine(
                mask.astype(np.uint8),
                matrix,
                (image_w, image_h),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            ).astype(mask.dtype, copy=False)
            for mask in mask_array
        ]
        all_masks = np.stack(warped) if warped else np.empty(
            (0, image_h, image_w), dtype=mask_array.dtype
        )
        transformed_masks = all_masks[keep]
        if is_single and len(transformed_masks) == 1:
            transformed_masks = transformed_masks[0]

    return transformed_image, transformed_boxes, transformed_masks, keep


def apply_affine_transform(
    image: np.ndarray,
    boxes: np.ndarray,
    masks: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Apply random rotation/scale/translation consistently to image labels."""
    transformed_image, transformed_boxes, transformed_masks, _ = (
        _apply_affine_transform_with_keep(image, boxes, masks)
    )
    return transformed_image, transformed_boxes, transformed_masks


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Convert an RGB image to float32 values in the range [0, 1]."""
    normalized = image.astype(np.float32)
    if normalized.size and normalized.max() > 1.0:
        normalized /= 255.0
    return np.clip(normalized, 0.0, 1.0)


def load_coco_annotations(
    annotation_path: Path,
) -> tuple[
    dict[int, dict[str, Any]],
    dict[int, list[dict[str, Any]]],
    dict[int, str],
]:
    """Load COCO image records, per-image annotations, and category names."""
    with Path(annotation_path).open("r", encoding="utf-8") as file:
        coco = json.load(file)
    for key in ("images", "annotations", "categories"):
        if not isinstance(coco.get(key), list):
            raise ValueError(f"COCO field '{key}' must be a list")

    images: dict[int, dict[str, Any]] = {}
    for image in coco["images"]:
        if not {"id", "file_name", "width", "height"}.issubset(image):
            raise ValueError(f"Invalid COCO image record: {image}")
        image_id = int(image["id"])
        if image_id in images:
            raise ValueError(f"Duplicate COCO image id: {image_id}")
        if float(image["width"]) <= 0 or float(image["height"]) <= 0:
            raise ValueError(f"Image {image_id} has invalid dimensions")
        images[image_id] = image

    categories: dict[int, str] = {}
    for category in coco["categories"]:
        if "id" not in category or not category.get("name"):
            raise ValueError(f"Invalid COCO category record: {category}")
        category_id = int(category["id"])
        if category_id in categories:
            raise ValueError(f"Duplicate COCO category id: {category_id}")
        categories[category_id] = str(category["name"])

    annotations_by_image: dict[int, list[dict[str, Any]]] = {
        image_id: [] for image_id in images
    }
    for annotation in coco["annotations"]:
        image_id = int(annotation.get("image_id", -1))
        category_id = int(annotation.get("category_id", -1))
        bbox = annotation.get("bbox")
        if image_id not in images or category_id not in categories:
            raise ValueError(
                f"Annotation {annotation.get('id')} references an unknown id"
            )
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f"Annotation {annotation.get('id')} has invalid bbox")
        x, y, width, height = (float(value) for value in bbox)
        if width <= 0 or height <= 0:
            raise ValueError(f"Annotation {annotation.get('id')} has empty bbox")
        annotations_by_image[image_id].append(annotation)
    return images, annotations_by_image, categories


class CustomCocoDataset(
    Dataset[tuple[torch.Tensor, dict[str, torch.Tensor]]]
):
    """Read COCO images and return normalized images with detection targets."""

    def __init__(
        self,
        images_dir: Path,
        annotation_path: Path,
        target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
        augment: bool = False,
        max_samples: int | None = None,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.annotation_path = Path(annotation_path)
        self.target_size = target_size
        self.augment = augment
        self.images, self.annotations_by_image, self.categories = (
            load_coco_annotations(self.annotation_path)
        )
        self.category_ids = sorted(self.categories)
        self.category_to_label = {
            category_id: index
            for index, category_id in enumerate(self.category_ids)
        }
        self.image_ids = sorted(self.images)
        if max_samples is not None:
            if max_samples <= 0:
                raise ValueError("max_samples must be positive")
            self.image_ids = self.image_ids[:max_samples]

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        image_id = self.image_ids[index]
        image_record = self.images[image_id]
        image_path = self.images_dir / str(image_record["file_name"])
        bgr_image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr_image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

        boxes: list[list[float]] = []
        labels: list[int] = []
        for annotation in self.annotations_by_image[image_id]:
            x, y, width, height = (
                float(value) for value in annotation["bbox"]
            )
            boxes.append([x, y, x + width, y + height])
            labels.append(
                self.category_to_label[int(annotation["category_id"])]
            )
        box_array = _box_array(boxes)
        label_array = np.asarray(labels, dtype=np.int64)

        image, box_array, masks = resize_sample(
            image, box_array, None, self.target_size
        )
        if self.augment:
            image, box_array, masks, keep = _apply_affine_transform_with_keep(
                image, box_array, masks
            )
            label_array = label_array[keep]

        image_tensor = torch.from_numpy(
            normalize_image(image).transpose(2, 0, 1).copy()
        )
        target = {
            "boxes": torch.as_tensor(box_array, dtype=torch.float32),
            "labels": torch.as_tensor(label_array, dtype=torch.int64),
            "image_id": torch.tensor(image_id, dtype=torch.int64),
            "size": torch.tensor(self.target_size, dtype=torch.int64),
        }
        return image_tensor, target


def _collate_detection_batch(
    batch: list[tuple[torch.Tensor, dict[str, torch.Tensor]]],
) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
    """Stack images while keeping variable-length targets as a list."""
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


def _seed_worker(worker_id: int) -> None:
    """Seed NumPy and Python random generators in each worker process."""
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_dataloader(
    dataset: CustomCocoDataset,
    batch_size: int = 4,
    shuffle: bool = True,
    seed: int = RANDOM_SEED,
    num_workers: int = 0,
) -> DataLoader[tuple[torch.Tensor, list[dict[str, torch.Tensor]]]]:
    """Build a reproducible CPU DataLoader with detection-aware collation."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative")
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=_collate_detection_batch,
        worker_init_fn=_seed_worker if num_workers else None,
        generator=generator,
        pin_memory=False,
    )
