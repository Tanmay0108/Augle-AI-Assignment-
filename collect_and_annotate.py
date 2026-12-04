"""Phase 1: Automated PCB image collection and zero-shot COCO annotation.

Scrapes high-resolution circuit board images via Playwright while respecting
robots.txt, deduplicates by SHA-256 hash, filters by resolution, runs CPU
Grounding DINO tiny inference on downscaled images, applies NMS, and exports
strictly validated COCO JSON with incremental resume support.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import random
import re
import time
import urllib.robotparser
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import numpy as np
import requests
import torch
from PIL import Image, ImageOps
from playwright.sync_api import BrowserContext, Page, sync_playwright
from tqdm import tqdm
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

RANDOM_SEED: int = 42
MODEL_ID: str = "IDEA-Research/grounding-dino-tiny"
TEXT_PROMPT: str = "chip . capacitor . connector ."
USER_AGENT: str = (
    "AugleAIAssignmentBot/1.0 "
    "(https://github.com/Tanmay0108/Augle-AI-Assignment-; "
    "educational-dataset-curation)"
)

DEFAULT_IMAGE_DIR: Path = Path("data/images")
DEFAULT_COCO_PATH: Path = Path("outputs/annotations.json")
DEFAULT_CACHE_PATH: Path = Path("outputs/annotations_cache.jsonl")
DEFAULT_LOG_PATH: Path = Path("outputs/collect.log")

MIN_IMAGE_SIDE: int = 512
MIN_FILE_BYTES: int = 15_000
MAX_INFER_SIDE: int = 800
CONFIDENCE_THRESHOLD: float = 0.14
TEXT_THRESHOLD: float = 0.14
NMS_IOU_THRESHOLD: float = 0.45
CROSS_CLASS_NMS_IOU: float = 0.70
MAX_BOX_AREA_RATIO: float = 0.55
MIN_BOX_SIDE_PX: float = 8.0
VALID_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
SKIP_NAME_TOKENS: tuple[str, ...] = (
    "logo",
    "icon",
    "diagram",
    "schematic",
    "symbol",
    "flag",
    "chart",
    "graph",
    "svg",
)

WIKIMEDIA_CATEGORIES: tuple[str, ...] = (
    "https://commons.wikimedia.org/wiki/Category:Computer_motherboards",
    "https://commons.wikimedia.org/wiki/Category:Motherboards",
    "https://commons.wikimedia.org/wiki/Category:Graphics_cards",
    "https://commons.wikimedia.org/wiki/Category:Expansion_cards",
    "https://commons.wikimedia.org/wiki/Category:Sound_cards",
    "https://commons.wikimedia.org/wiki/Category:Network_interface_cards",
    "https://commons.wikimedia.org/wiki/Category:Printed_circuit_boards",
    "https://commons.wikimedia.org/wiki/Category:Raspberry_Pi",
    "https://commons.wikimedia.org/wiki/Category:Arduino",
    "https://commons.wikimedia.org/wiki/Category:Electronic_circuit_boards",
)

ARCHIVE_SEARCH_URLS: tuple[str, ...] = (
    "https://archive.org/search?query=printed+circuit+board+PCB"
    "&and%5B%5D=mediatype%3A%22image%22",
    "https://archive.org/search?query=motherboard+circuit+board"
    "&and%5B%5D=mediatype%3A%22image%22",
)

CATEGORIES: list[dict[str, Any]] = [
    {"id": 1, "name": "chip", "supercategory": "pcb_component"},
    {"id": 2, "name": "capacitor", "supercategory": "pcb_component"},
    {"id": 3, "name": "connector", "supercategory": "pcb_component"},
]
CATEGORY_NAME_TO_ID: dict[str, int] = {
    cat["name"]: int(cat["id"]) for cat in CATEGORIES
}

LOGGER = logging.getLogger("collect_and_annotate")


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds for reproducible sampling and inference."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def setup_logging(log_path: Path) -> None:
    """Configure console and UTF-8 file logging."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    LOGGER.addHandler(stream_handler)
    LOGGER.addHandler(file_handler)


def is_url_allowed(
    url: str,
    robots_cache: dict[str, urllib.robotparser.RobotFileParser | None],
) -> bool:
    """Check robots.txt compliance for a target URL."""
    parsed = urlparse(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    if origin not in robots_cache:
        robots_url = f"{origin}/robots.txt"
        parser = urllib.robotparser.RobotFileParser()
        try:
            resp = requests.get(
                robots_url,
                headers={"User-Agent": USER_AGENT},
                timeout=15,
            )
            if resp.status_code == 200:
                parser.parse(resp.text.splitlines())
                robots_cache[origin] = parser
            else:
                robots_cache[origin] = None
        except requests.RequestException as exc:
            LOGGER.warning("Could not fetch %s: %s", robots_url, exc)
            robots_cache[origin] = None
    cached = robots_cache[origin]
    if cached is None:
        return True
    return bool(cached.can_fetch("*", url))


def compute_sha256(data: bytes) -> str:
    """Return hex SHA-256 digest for raw bytes."""
    return hashlib.sha256(data).hexdigest()


def load_existing_images(
    image_dir: Path,
) -> tuple[list[Path], set[str]]:
    """Index existing valid images and their SHA-256 hashes."""
    image_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    hashes: set[str] = set()
    for path in sorted(image_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in VALID_EXTS:
            continue
        raw = path.read_bytes()
        hashes.add(compute_sha256(raw))
        paths.append(path)
    return paths, hashes


def wikimedia_thumb_to_candidates(thumb_url: str) -> list[str]:
    """Convert Wikimedia thumbnail URL to 1280px and full-size candidates."""
    clean_url = thumb_url.split("?")[0]
    if clean_url.startswith("//"):
        clean_url = f"https:{clean_url}"
    match = re.match(
        r"^https://(?:thumb|upload)\.wikimedia\.org/wikipedia/commons/thumb/"
        r"([^/]+/[^/]+/([^/]+))/\d+px-[^/]+$",
        clean_url,
    )
    if not match:
        return [clean_url]
    rel_path, orig_name = match.groups()
    ext = Path(orig_name).suffix.lower()
    if ext not in VALID_EXTS:
        return []
    hd_thumb = (
        "https://thumb.wikimedia.org/wikipedia/commons/thumb/"
        f"{rel_path}/1280px-{orig_name}"
    )
    full_url = f"https://upload.wikimedia.org/wikipedia/commons/{rel_path}"
    return [hd_thumb, full_url]


def should_skip_candidate(url: str) -> bool:
    """Filter out obvious non-photo assets by URL filename tokens."""
    lower = url.lower()
    if any(tok in lower for tok in SKIP_NAME_TOKENS):
        return True
    path_lower = urlparse(lower).path
    return Path(path_lower).suffix not in VALID_EXTS


def download_image_bytes(
    url: str,
    session: requests.Session,
    max_retries: int = 3,
) -> bytes | None:
    """Download image bytes with retries and exponential backoff."""
    for attempt in range(max_retries):
        try:
            resp = session.get(url, timeout=25)
            if resp.status_code == 200:
                content_type = resp.headers.get("Content-Type", "").lower()
                if "image" in content_type or len(resp.content) > 0:
                    return resp.content
            if resp.status_code in (429, 500, 502, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                delay = (
                    float(retry_after)
                    if retry_after and retry_after.isdigit()
                    else 1.5 * (2**attempt)
                )
                time.sleep(min(delay, 12.0))
                continue
            return None
        except requests.RequestException:
            time.sleep(1.5 * (2**attempt))
    return None


def validate_and_save_image(
    raw_bytes: bytes,
    image_dir: Path,
    seen_hashes: set[str],
    min_side: int = MIN_IMAGE_SIDE,
) -> Path | None:
    """Verify hash uniqueness, decode image, enforce min resolution, save."""
    if len(raw_bytes) < MIN_FILE_BYTES:
        return None
    digest = compute_sha256(raw_bytes)
    if digest in seen_hashes:
        return None
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            width, height = img.size
            if min(width, height) < min_side:
                return None
            rgb_img = img.convert("RGB")
            out_path = image_dir / f"pcb_{digest[:12]}.jpg"
            rgb_img.save(out_path, format="JPEG", quality=92)
    except Exception:
        return None
    seen_hashes.add(digest)
    return out_path


def navigate_with_retries(
    page: Page,
    url: str,
    max_retries: int = 3,
) -> bool:
    """Navigate Playwright page with retries."""
    for attempt in range(max_retries):
        try:
            resp = page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=30_000,
            )
            if resp is not None and resp.status < 400:
                return True
        except Exception as exc:
            LOGGER.warning(
                "Navigation error (%s) attempt %d/%d: %s",
                url,
                attempt + 1,
                max_retries,
                exc,
            )
        time.sleep(1.5 * (2**attempt))
    return False


def collect_wikimedia_urls(
    context: BrowserContext,
    robots_cache: dict[str, urllib.robotparser.RobotFileParser | None],
    target_urls: int,
    max_pages_per_cat: int = 3,
) -> list[list[str]]:
    """Collect candidate Wikimedia Commons image URLs via Playwright."""
    candidates: list[list[str]] = []
    seen_pages: set[str] = set()
    page = context.new_page()
    try:
        for cat_url in WIKIMEDIA_CATEGORIES:
            current_url: str | None = cat_url
            pages_visited = 0
            while (
                current_url
                and pages_visited < max_pages_per_cat
                and len(candidates) < target_urls
            ):
                if current_url in seen_pages:
                    break
                if not is_url_allowed(current_url, robots_cache):
                    LOGGER.warning("Blocked by robots.txt: %s", current_url)
                    break
                seen_pages.add(current_url)
                if not navigate_with_retries(page, current_url):
                    break
                pages_visited += 1
                img_srcs = page.eval_on_selector_all(
                    "ul.gallery li.gallerybox img",
                    "els => els.map(e => e.getAttribute('src') || '')",
                )
                for src in img_srcs:
                    if not src:
                        continue
                    urls = wikimedia_thumb_to_candidates(src)
                    urls = [u for u in urls if not should_skip_candidate(u)]
                    if urls:
                        candidates.append(urls)
                next_href = page.evaluate(
                    """() => {
                        const links = Array.from(
                            document.querySelectorAll('#mw-category-media a')
                        );
                        const nxt = links.find(
                            a => a.textContent.trim().toLowerCase()
                                === 'next page'
                        );
                        return nxt ? nxt.getAttribute('href') : null;
                    }"""
                )
                current_url = (
                    urljoin(current_url, next_href) if next_href else None
                )
                time.sleep(0.4)
            if len(candidates) >= target_urls:
                break
    finally:
        page.close()
    return candidates


def collect_archive_urls(
    context: BrowserContext,
    robots_cache: dict[str, urllib.robotparser.RobotFileParser | None],
    target_urls: int,
) -> list[list[str]]:
    """Fallback scraper using Internet Archive image search via Playwright."""
    candidates: list[list[str]] = []
    page = context.new_page()
    try:
        for search_url in ARCHIVE_SEARCH_URLS:
            if not is_url_allowed(search_url, robots_cache):
                LOGGER.warning("Blocked by robots.txt: %s", search_url)
                continue
            if not navigate_with_retries(page, search_url):
                continue
            page.wait_for_timeout(2000)
            hrefs = page.evaluate(
                """() => Array.from(
                    document.querySelectorAll('a[href*="/details/"]')
                ).map(a => a.getAttribute('href'))"""
            )
            detail_urls = []
            seen_ids: set[str] = set()
            for href in hrefs:
                if not href:
                    continue
                full = urljoin("https://archive.org", href)
                item_id = full.rstrip("/").split("/")[-1]
                if item_id and item_id not in seen_ids:
                    seen_ids.add(item_id)
                    detail_urls.append(full)
            for detail_url in detail_urls[:target_urls]:
                if len(candidates) >= target_urls:
                    break
                if not is_url_allowed(detail_url, robots_cache):
                    continue
                if not navigate_with_retries(page, detail_url):
                    continue
                img_urls = page.evaluate(
                    """() => Array.from(document.querySelectorAll('a'))
                        .map(a => a.getAttribute('href') || '')
                        .filter(h => /\\.(jpe?g|png|webp)$/i.test(h))"""
                )
                for img_href in img_urls:
                    abs_url = urljoin(detail_url, img_href)
                    if not should_skip_candidate(abs_url):
                        candidates.append([abs_url])
                        break
                time.sleep(0.4)
    finally:
        page.close()
    return candidates


def download_candidates(
    candidate_groups: list[list[str]],
    image_dir: Path,
    seen_hashes: set[str],
    robots_cache: dict[str, urllib.robotparser.RobotFileParser | None],
    target_total: int,
    current_count: int,
    source_name: str,
) -> list[Path]:
    """Download, verify resolution, and save unique images."""
    saved: list[Path] = []
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    try:
        for url_group in candidate_groups:
            if current_count + len(saved) >= target_total:
                break
            for url in url_group:
                if not is_url_allowed(url, robots_cache):
                    continue
                raw = download_image_bytes(url, session)
                if raw is None:
                    continue
                out_path = validate_and_save_image(
                    raw,
                    image_dir,
                    seen_hashes,
                )
                if out_path is not None:
                    saved.append(out_path)
                    LOGGER.info(
                        "[%s] Saved (%d/%d): %s",
                        source_name,
                        current_count + len(saved),
                        target_total,
                        out_path.name,
                    )
                    break
            time.sleep(0.25)
    finally:
        session.close()
    return saved


def scrape_images(
    output_dir: Path,
    target_count: int = 150,
    resume: bool = False,
) -> list[Path]:
    """Scrape high-resolution PCB images via Playwright with fallback."""
    existing_paths, seen_hashes = load_existing_images(output_dir)
    if resume and len(existing_paths) >= target_count:
        LOGGER.info(
            "Resume: %d images already exist in %s (target %d).",
            len(existing_paths),
            output_dir,
            target_count,
        )
        return existing_paths[:target_count]

    if not resume:
        seen_hashes_active = seen_hashes
    else:
        seen_hashes_active = seen_hashes

    robots_cache: dict[str, urllib.robotparser.RobotFileParser | None] = {}
    saved_paths: list[Path] = list(existing_paths) if resume else []
    needed = max(0, target_count - len(saved_paths))
    LOGGER.info(
        "Starting Playwright scrape: target=%d, existing=%d, needed=%d",
        target_count,
        len(saved_paths),
        needed,
    )

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(user_agent=USER_AGENT)
        try:
            wiki_candidates = collect_wikimedia_urls(
                context,
                robots_cache,
                target_urls=max(needed * 3, 30),
            )
            LOGGER.info(
                "Primary source (Wikimedia) yielded %d candidate URLs.",
                len(wiki_candidates),
            )
            wiki_saved = download_candidates(
                wiki_candidates,
                output_dir,
                seen_hashes_active,
                robots_cache,
                target_total=target_count,
                current_count=len(saved_paths),
                source_name="wikimedia",
            )
            saved_paths.extend(wiki_saved)

            if len(saved_paths) < target_count:
                LOGGER.warning(
                    "Primary source yielded %d/%d valid images; falling back "
                    "to Internet Archive.",
                    len(saved_paths),
                    target_count,
                )
                remaining = target_count - len(saved_paths)
                ia_candidates = collect_archive_urls(
                    context,
                    robots_cache,
                    target_urls=max(remaining * 3, 20),
                )
                LOGGER.info(
                    "Fallback source (Internet Archive) yielded %d URLs.",
                    len(ia_candidates),
                )
                ia_saved = download_candidates(
                    ia_candidates,
                    output_dir,
                    seen_hashes_active,
                    robots_cache,
                    target_total=target_count,
                    current_count=len(saved_paths),
                    source_name="internet_archive",
                )
                saved_paths.extend(ia_saved)
        finally:
            context.close()
            browser.close()

    LOGGER.info("Scraping complete. Total images: %d", len(saved_paths))
    return saved_paths[:target_count]


def downscale_for_inference(
    image: Image.Image,
    max_side: int = MAX_INFER_SIDE,
) -> tuple[Image.Image, float]:
    """Resize image so longest side <= ``max_side``, returning scale factor."""
    orig_w, orig_h = image.size
    longest = max(orig_w, orig_h)
    if longest <= max_side:
        return image, 1.0
    scale = max_side / float(longest)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    return resized, scale


def normalize_label(raw_label: str) -> str | None:
    """Map raw Grounding DINO text label to one canonical category."""
    cleaned = raw_label.strip().lower()
    if cleaned in CATEGORY_NAME_TO_ID:
        return cleaned
    if "capac" in cleaned and "capacitor" not in cleaned:
        cleaned = cleaned.replace("capac", "capacitor")
    matched = [name for name in CATEGORY_NAME_TO_ID if name in cleaned]
    if len(matched) == 1:
        return matched[0]
    return None


def compute_iou_xyxy(box_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute IoU between one [x1,y1,x2,y2] box and an array of boxes."""
    x1 = np.maximum(box_a[0], boxes_b[:, 0])
    y1 = np.maximum(box_a[1], boxes_b[:, 1])
    x2 = np.minimum(box_a[2], boxes_b[:, 2])
    y2 = np.minimum(box_a[3], boxes_b[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = max(0.0, float((box_a[2] - box_a[0]) * (box_a[3] - box_a[1])))
    areas_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = np.maximum(1e-6, area_a + areas_b - inter)
    return inter / union


def apply_nms(
    detections: list[dict[str, Any]],
    iou_threshold: float = NMS_IOU_THRESHOLD,
    cross_class_iou: float = CROSS_CLASS_NMS_IOU,
) -> list[dict[str, Any]]:
    """Suppress duplicate overlapping boxes (per-class and cross-class)."""
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: d["score"], reverse=True)
    kept: list[dict[str, Any]] = []
    for cand in ordered:
        cand_box = np.array(cand["xyxy"], dtype=np.float32)
        drop = False
        for prev in kept:
            prev_box = np.array(prev["xyxy"], dtype=np.float32)
            iou = float(compute_iou_xyxy(cand_box, prev_box[None, :])[0])
            limit = (
                iou_threshold
                if cand["category_id"] == prev["category_id"]
                else cross_class_iou
            )
            if iou >= limit:
                drop = True
                break
        if not drop:
            kept.append(cand)
    return kept


def load_grounding_dino() -> tuple[Any, Any]:
    """Load Grounding DINO tiny processor and model onto CPU."""
    LOGGER.info("Loading %s on CPU...", MODEL_ID)
    try:
        processor = AutoProcessor.from_pretrained(
            MODEL_ID,
            local_files_only=True,
        )
        model = AutoModelForZeroShotObjectDetection.from_pretrained(
            MODEL_ID,
            local_files_only=True,
        )
    except OSError:
        processor = AutoProcessor.from_pretrained(MODEL_ID)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID)
    model.to(torch.device("cpu"))
    model.eval()
    return processor, model


def detect_single_image(
    image_path: Path,
    processor: Any,
    model: Any,
) -> dict[str, Any]:
    """Run Grounding DINO inference on one image and return rescaled boxes."""
    t_start = time.perf_counter()
    with Image.open(image_path) as raw_img:
        rgb_img = ImageOps.exif_transpose(raw_img).convert("RGB")
    orig_w, orig_h = rgb_img.size
    resized_img, scale = downscale_for_inference(rgb_img, MAX_INFER_SIDE)
    res_w, res_h = resized_img.size

    inputs = processor(
        images=resized_img,
        text=TEXT_PROMPT,
        return_tensors="pt",
        do_resize=False,
    )
    with torch.inference_mode():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=CONFIDENCE_THRESHOLD,
        text_threshold=TEXT_THRESHOLD,
        target_sizes=[(res_h, res_w)],
    )[0]

    raw_labels = results.get("text_labels") or results.get("labels", [])
    raw_boxes = results["boxes"].cpu().numpy()
    raw_scores = results["scores"].cpu().numpy()

    img_area = float(orig_w * orig_h)
    candidates: list[dict[str, Any]] = []
    for box, score, raw_lbl in zip(raw_boxes, raw_scores, raw_labels):
        canon = normalize_label(str(raw_lbl))
        if canon is None:
            continue
        x1 = float(np.clip(box[0] / scale, 0.0, float(orig_w)))
        y1 = float(np.clip(box[1] / scale, 0.0, float(orig_h)))
        x2 = float(np.clip(box[2] / scale, 0.0, float(orig_w)))
        y2 = float(np.clip(box[3] / scale, 0.0, float(orig_h)))
        w = x2 - x1
        h = y2 - y1
        if w < MIN_BOX_SIDE_PX or h < MIN_BOX_SIDE_PX:
            continue
        if (w * h) / max(1.0, img_area) > MAX_BOX_AREA_RATIO:
            continue
        candidates.append(
            {
                "category_id": CATEGORY_NAME_TO_ID[canon],
                "category_name": canon,
                "score": float(score),
                "xyxy": [x1, y1, x2, y2],
            }
        )

    kept = apply_nms(candidates)
    elapsed_s = time.perf_counter() - t_start
    return {
        "file_name": image_path.name,
        "width": orig_w,
        "height": orig_h,
        "elapsed_s": round(elapsed_s, 3),
        "detections": kept,
    }


def load_annotation_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    """Load incremental JSONL annotation cache keyed by image filename."""
    cached: dict[str, dict[str, Any]] = {}
    if not cache_path.exists():
        return cached
    with cache_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            cached[str(record["file_name"])] = record
    return cached


def append_annotation_cache(
    cache_path: Path,
    record: dict[str, Any],
) -> None:
    """Append one image's annotation record incrementally to JSONL cache."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
        handle.flush()


def build_coco_dataset(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Assemble per-image detection records into strict COCO JSON."""
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    ann_id = 1

    for img_id, rec in enumerate(records, start=1):
        img_w = int(rec["width"])
        img_h = int(rec["height"])
        images.append(
            {
                "id": img_id,
                "file_name": str(rec["file_name"]),
                "width": img_w,
                "height": img_h,
            }
        )
        for det in rec["detections"]:
            x1, y1, x2, y2 = det["xyxy"]
            x = round(max(0.0, min(float(x1), float(img_w))), 2)
            y = round(max(0.0, min(float(y1), float(img_h))), 2)
            w = round(max(0.0, min(float(x2) - x, float(img_w) - x)), 2)
            h = round(max(0.0, min(float(y2) - y, float(img_h) - y)), 2)
            area = round(w * h, 2)
            if w <= 0.0 or h <= 0.0 or area <= 0.0:
                continue
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": int(det["category_id"]),
                    "bbox": [x, y, w, h],
                    "area": area,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    return {
        "info": {
            "description": "Auto-curated PCB Components Dataset (COCO)",
            "version": "1.0",
            "year": datetime.now(timezone.utc).year,
            "contributor": "collect_and_annotate.py",
            "date_created": datetime.now(timezone.utc).isoformat(),
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": CATEGORIES,
    }


def validate_coco_schema(coco_data: dict[str, Any]) -> bool:
    """Strictly validate COCO JSON schema and geometry; raise on failure."""
    required_top = {"info", "images", "annotations", "categories"}
    if not isinstance(coco_data, dict):
        raise ValueError("COCO dataset must be a dict.")
    missing_top = required_top - set(coco_data.keys())
    if missing_top:
        raise ValueError(f"Missing top-level COCO keys: {sorted(missing_top)}")
    if not isinstance(coco_data["info"], dict):
        raise ValueError("COCO 'info' must be a dict.")

    for key in ("images", "annotations", "categories"):
        if not isinstance(coco_data[key], list):
            raise ValueError(f"COCO '{key}' must be a list.")

    if not coco_data["images"]:
        raise ValueError("COCO 'images' list must not be empty.")
    if not coco_data["categories"]:
        raise ValueError("COCO 'categories' list must not be empty.")

    category_ids: set[int] = set()
    for cat in coco_data["categories"]:
        if not isinstance(cat, dict) or "id" not in cat or "name" not in cat:
            raise ValueError(f"Invalid category entry: {cat}")
        cid = cat["id"]
        if not isinstance(cid, int) or cid in category_ids:
            raise ValueError(f"Duplicate or non-int category id: {cid}")
        if not isinstance(cat["name"], str) or not cat["name"].strip():
            raise ValueError(f"Invalid category name: {cat}")
        category_ids.add(cid)

    image_dims: dict[int, tuple[float, float]] = {}
    for img in coco_data["images"]:
        req_img = {"id", "file_name", "width", "height"}
        if not isinstance(img, dict) or not req_img.issubset(img.keys()):
            raise ValueError(f"Invalid image entry: {img}")
        iid = img["id"]
        if not isinstance(iid, int) or iid in image_dims:
            raise ValueError(f"Duplicate or non-int image id: {iid}")
        if not isinstance(img["file_name"], str) or not img["file_name"]:
            raise ValueError(f"Invalid image file_name: {img}")
        w, h = float(img["width"]), float(img["height"])
        if w <= 0.0 or h <= 0.0:
            raise ValueError(f"Non-positive image dims for id={iid}: {w}x{h}")
        image_dims[iid] = (w, h)

    ann_ids: set[int] = set()
    for ann in coco_data["annotations"]:
        req_ann = {
            "id",
            "image_id",
            "category_id",
            "bbox",
            "area",
            "iscrowd",
        }
        if not isinstance(ann, dict) or not req_ann.issubset(ann.keys()):
            raise ValueError(f"Invalid annotation entry: {ann}")
        aid = ann["id"]
        if not isinstance(aid, int) or aid in ann_ids:
            raise ValueError(f"Duplicate or non-int annotation id: {aid}")
        ann_ids.add(aid)

        iid = ann["image_id"]
        cid = ann["category_id"]
        if iid not in image_dims:
            raise ValueError(
                f"Annotation {aid} references missing image {iid}"
            )
        if cid not in category_ids:
            raise ValueError(
                f"Annotation {aid} references missing category {cid}"
            )
        if ann["iscrowd"] not in (0, 1):
            raise ValueError(f"Annotation {aid} has invalid iscrowd")

        bbox = ann["bbox"]
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f"Annotation {aid} bbox must have 4 elements")
        bx, by, bw, bh = [float(v) for v in bbox]
        img_w, img_h = image_dims[iid]
        if bw <= 0.0 or bh <= 0.0:
            raise ValueError(f"Annotation {aid} non-positive bbox size")
        if bx < 0.0 or by < 0.0:
            raise ValueError(f"Annotation {aid} negative bbox origin")
        if bx + bw > img_w + 1e-3 or by + bh > img_h + 1e-3:
            raise ValueError(
                f"Annotation {aid} bbox exceeds image {iid} bounds "
                f"({bx + bw} > {img_w} or {by + bh} > {img_h})"
            )
        if float(ann["area"]) <= 0.0:
            raise ValueError(f"Annotation {aid} non-positive area")

    return True


def save_coco_json(coco_data: dict[str, Any], output_path: Path) -> None:
    """Validate COCO schema and atomically write JSON to disk."""
    validate_coco_schema(coco_data)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(coco_data, indent=2), encoding="utf-8")
    tmp_path.replace(output_path)


def annotate_images(
    image_dir: Path,
    coco_path: Path,
    cache_path: Path,
    limit: int | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Annotate images with Grounding DINO tiny and save COCO JSON."""
    image_paths, _ = load_existing_images(image_dir)
    if limit is not None:
        image_paths = image_paths[:limit]
    if not image_paths:
        raise FileNotFoundError(f"No valid images found in {image_dir}")

    if resume:
        cached = load_annotation_cache(cache_path)
    else:
        cached = {}
        if cache_path.exists():
            cache_path.unlink()

    pending = [p for p in image_paths if p.name not in cached]
    LOGGER.info(
        "Annotation start: total=%d, cached=%d, pending=%d",
        len(image_paths),
        len(image_paths) - len(pending),
        len(pending),
    )

    if pending:
        processor, model = load_grounding_dino()
        for idx, img_path in enumerate(
            tqdm(pending, desc="Annotating", unit="img"), start=1
        ):
            record = detect_single_image(img_path, processor, model)
            cached[img_path.name] = record
            append_annotation_cache(cache_path, record)
            LOGGER.info(
                "Annotated [%d/%d] %s (%dx%d) -> %d boxes in %.2fs",
                idx,
                len(pending),
                img_path.name,
                record["width"],
                record["height"],
                len(record["detections"]),
                record["elapsed_s"],
            )
            if idx % 20 == 0:
                partial_records = [
                    cached[p.name] for p in image_paths if p.name in cached
                ]
                partial_coco = build_coco_dataset(partial_records)
                save_coco_json(partial_coco, coco_path)

    ordered_records = [cached[p.name] for p in image_paths if p.name in cached]
    coco_data = build_coco_dataset(ordered_records)
    save_coco_json(coco_data, coco_path)

    counts: Counter[str] = Counter()
    id_to_name = {int(c["id"]): str(c["name"]) for c in CATEGORIES}
    for ann in coco_data["annotations"]:
        counts[id_to_name[int(ann["category_id"])]] += 1
    times = [float(r["elapsed_s"]) for r in ordered_records]
    mean_s = sum(times) / max(1, len(times))
    LOGGER.info(
        "COCO saved to %s | images=%d | annotations=%d | mean_time=%.2fs/img "
        "| class_counts=%s",
        coco_path,
        len(coco_data["images"]),
        len(coco_data["annotations"]),
        mean_s,
        dict(counts),
    )
    return coco_data


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Scrape PCB images and auto-annotate to COCO JSON."
    )
    parser.add_argument(
        "--scrape",
        action="store_true",
        help="Run Playwright image scraping.",
    )
    parser.add_argument(
        "--annotate",
        action="store_true",
        help="Run Grounding DINO tiny auto-annotation.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of images to scrape/annotate (default: 150).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing images and incremental annotation cache.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for Phase 1 collection and annotation."""
    set_seed(RANDOM_SEED)
    setup_logging(DEFAULT_LOG_PATH)
    args = parse_args()

    run_scrape = args.scrape or (not args.scrape and not args.annotate)
    run_annotate = args.annotate or (not args.scrape and not args.annotate)
    scrape_target = args.limit if args.limit is not None else 150

    if run_scrape:
        scrape_images(
            output_dir=DEFAULT_IMAGE_DIR,
            target_count=scrape_target,
            resume=args.resume,
        )
    if run_annotate:
        annotate_images(
            image_dir=DEFAULT_IMAGE_DIR,
            coco_path=DEFAULT_COCO_PATH,
            cache_path=DEFAULT_CACHE_PATH,
            limit=args.limit,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()
