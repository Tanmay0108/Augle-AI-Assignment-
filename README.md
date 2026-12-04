# Automated Curation, Vision Training & LLM Data Auditing

Lightweight, CPU-only end-to-end AI/ML pipeline skeleton aligned with
[`project_requirements_checklist.txt`](project_requirements_checklist.txt).

## Repository Structure

- `collect_and_annotate.py` — Phase 1: Playwright image scraping (`>= 150` images), zero-shot foundation-model annotation, and strict COCO JSON generation/validation.
- `dataset.py` — Phase 1.4 & 2.1: Custom PyTorch `Dataset` / `DataLoader` and OpenCV preprocessing (resizing, normalization, affine augmentations with geometry-consistent bounding-box/mask transforms).
- `train.py` — Phase 2: Custom lightweight CNN built from scratch (no pretrained backbones), manual PyTorch training loop, custom loss, LR scheduler, early stopping, and TensorBoard/W&B hooks.
- `llm_auditor.py` — Phase 3: Agentic RAG auditor over COCO JSON annotations and training metrics with custom Python tool calling.
- `requirements.txt` — Strictly pinned dependency versions.
- `.gitignore` — Excludes `.env`, `data/`, `runs/`, `.venv/`, and cache artifacts.

## Setup Guide (CPU-Only)

1. Create and activate the virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies (CPU-only PyTorch + pinned requirements):

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Copy/configure environment variables in `.env` (API keys for Phase 3 LLM auditor, optional W&B key).

## Architecture Notes & Justification

*(To be completed during Phase 2 implementation: depth, kernel sizes, skip connections, and CPU-efficiency trade-offs.)*

## Pipeline Usage

*(To be completed as each phase is implemented.)*

## End-to-End Demo Run & Sample Outputs

*(To be populated with logged outputs from the final end-to-end run.)*
