"""Phase 1: Automated image collection and zero-shot annotation.

Skeleton module for Playwright scraping (>=150 images), zero-shot object
annotation, strict COCO JSON formatting, and schema validation.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

RANDOM_SEED: int = 42


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds for reproducible collection and sampling."""
    random.seed(seed)


def scrape_images(
    query: str,
    output_dir: Path,
    min_images: int = 150,
) -> list[Path]:
    """Scrape at least ``min_images`` high-resolution images via Playwright."""
    raise NotImplementedError("Playwright scraping not implemented yet.")


def annotate_images(
    image_paths: list[Path],
    text_prompt: str,
) -> list[dict[str, Any]]:
    """Run zero-shot foundation-model detection/segmentation on images."""
    raise NotImplementedError("Zero-shot annotation not implemented yet.")


def build_coco_dataset(
    image_paths: list[Path],
    raw_annotations: list[dict[str, Any]],
    category_name: str,
) -> dict[str, Any]:
    """Assemble images and annotations into strict COCO JSON structure."""
    raise NotImplementedError("COCO dataset assembly not implemented yet.")


def validate_coco_schema(coco_data: dict[str, Any]) -> bool:
    """Validate COCO JSON structure and annotation integrity."""
    raise NotImplementedError("COCO schema validation not implemented yet.")


def save_coco_json(coco_data: dict[str, Any], output_path: Path) -> None:
    """Persist validated COCO JSON dictionary to disk."""
    raise NotImplementedError("COCO JSON persistence not implemented yet.")


def main() -> None:
    """Entry point for Phase 1 data collection and annotation."""
    set_seed(RANDOM_SEED)


if __name__ == "__main__":
    main()
