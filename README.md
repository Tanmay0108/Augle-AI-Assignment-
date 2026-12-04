# PCB Data Curation, Training, and Audit Pipeline

An AI/ML engineering assignment project for collecting PCB images, creating COCO annotations, training a custom vision model, and auditing the data with an agentic RAG interface.

> **Project status:** Image collection and annotation are complete. The Phase 3 auditor and Streamlit interface are implemented. Phase 2 dataset preprocessing, model training, and experiment tracking are still skeletons; no training metrics exist yet. This README records both completed work and remaining work instead of presenting unfinished phases as complete.

## Project flow

```mermaid
flowchart LR
    A[PCB image sources] --> B[Phase 1: scrape and auto-label<br/>COMPLETE]
    B --> C[COCO annotations<br/>155 images · 506 boxes]
    C --> D[Phase 2: dataset and OpenCV transforms<br/>PENDING]
    D --> E[Custom CNN training and tracking<br/>PENDING]
    E -. later .-> F[metrics.jsonl]
    C --> G[Phase 3: document ingestion and embeddings<br/>COMPLETE]
    F -. optional input .-> G
    G --> H[Persistent vector search]
    H --> I[Grounded questions and Python audit tools]
    I --> J[Streamlit dashboard]
```

## Current status

| Area | Status | Notes |
| --- | --- | --- |
| PCB image collection | Complete | 155 images are present under `data/images/`. |
| Auto-labeling and COCO output | Complete | `outputs/annotations.json` contains 506 annotations across three classes. |
| COCO dataset loader and OpenCV preprocessing | Not implemented | `dataset.py` currently contains `NotImplementedError` placeholders. |
| Custom CNN and training loop | Not implemented | `train.py` currently contains `NotImplementedError` placeholders. |
| W&B or TensorBoard logging | Not implemented | No training run or epoch metrics have been produced. |
| RAG auditor and tools | Implemented | `llm_auditor.py` ingests COCO and optional metrics, retrieves chunks, and uses Groq function calling. |
| Streamlit dashboard | Implemented | `app.py` shows dataset summaries, charts, sample questions, and grounded answers. |
| Metrics file | Not available yet | The auditor handles a missing `outputs/metrics.jsonl` without inventing values. |
| Exact dependency pins | Incomplete | Several original dependencies are pinned; newly added RAG and UI packages are currently unpinned in `requirements.txt`. |
| Private repository submission | Pending user action | Push the final code to a private GitHub repository and share access as required by the assignment. |

## Dataset

The current COCO export describes **155 images** and **506 bounding-box annotations**. Category IDs and counts are:

| ID | Category | Annotations | Share |
| ---: | --- | ---: | ---: |
| 1 | chip | 84 | 16.60% |
| 2 | capacitor | 143 | 28.26% |
| 3 | connector | 279 | 55.14% |

Bounding boxes use `[x, y, width, height]` in pixels. Box area is computed as `width × height`; relative area is box area divided by image area. The current class imbalance ratio is `279 / 84 = 3.32:1`.

The Phase 1 script uses Playwright for image collection and Grounding DINO Tiny for CPU inference. It writes the COCO export, keeps an annotation cache for resuming work, and validates the COCO structure before saving.

## Components

- [`collect_and_annotate.py`](collect_and_annotate.py) — image collection, Grounding DINO inference, box filtering, COCO export, and validation.
- [`dataset.py`](dataset.py) — intended COCO Dataset/DataLoader and OpenCV resizing, normalization, and affine transforms. **Implementation remains pending.**
- [`train.py`](train.py) — intended custom CNN, loss, training loop, scheduler, early stopping, and tracking. **Implementation remains pending.**
- [`llm_auditor.py`](llm_auditor.py) — source ingestion, chunking, embeddings, persistent vector search, Groq tool calling, CLI, and demo outputs.
- [`app.py`](app.py) — Streamlit dashboard that imports auditor functions rather than duplicating audit logic.
- [`tests/test_tools.py`](tests/test_tools.py) — small hand-checkable tests for the audit tools.
- [`requirements.txt`](requirements.txt) — Python dependencies; complete exact pinning for recently added UI/RAG packages before final submission.

### Auditor behavior

The auditor creates a dataset overview, category summaries, per-image summaries in groups of about ten, a training overview, and one document per metric epoch when metrics are present. It uses `BAAI/bge-small-en-v1.5` embeddings and a persistent ChromaDB cosine collection; a NumPy cosine store is used if ChromaDB cannot be imported. Source hashes make unchanged ingestion reusable and changed sources rebuild the index.

The default Groq model is `openai/gpt-oss-120b`; set `GROQ_MODEL` to use another model that supports tool calling. Cross-encoder reranking is optional and off by default. Audit tools compute small relative-area boxes, class distribution and imbalance, bbox area statistics, training summary, and images without annotations.

## Setup (Windows, CPU)

Create the environment and install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The requirements file selects CPU-only PyTorch through the PyTorch CPU package index. Create a local `.env` from the example and add your Groq API key:

```powershell
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` in `.env`. `GROQ_MODEL` is optional; it defaults to `openai/gpt-oss-120b`. Do not commit `.env` or API keys.

## Run the auditor

Build or refresh the index:

```powershell
python llm_auditor.py --ingest
```

Ask one question or run the five-query demo:

```powershell
python llm_auditor.py --ask "Is the dataset class-balanced?"
python llm_auditor.py --demo
```

The demo writes `outputs/demo_run.json` and `outputs/demo_run.log`. The first query is retrieval-only; other questions demonstrate small-box analysis, class imbalance, missing training metrics, and a question that the dataset cannot answer.

## Streamlit dashboard

```powershell
streamlit run app.py
```

The dashboard provides four summary cards, a class distribution chart, a log-scale bbox-area histogram, training-loss curves when metrics exist, and a chat panel with sample questions. COCO and metrics paths, retrieval count, reranking, and Groq model are configurable in the sidebar. The **Re-ingest** button refreshes the local index. Missing metrics are shown as a quiet note under the training chart, not as a warning.

## Training metrics

When Phase 2 is implemented, it should write one JSON object per epoch to `outputs/metrics.jsonl`, for example:

```json
{"epoch": 1, "train_loss": 0.69, "val_loss": 0.71, "val_f1": 0.52, "lr": 0.001}
```

Until that file exists, the dashboard omits the loss curve and the auditor reports metrics as unavailable. It does not fabricate training results.

## Demo output recorded

The latest successful demo run produced the following results from the current annotation file:

| Query | Observed result |
| --- | --- |
| Small boxes (`relative_area ≤ 0.005`) | 70 boxes (about 13.8% of 506); tool returned the ten smallest. |
| Class balance | 279 connectors, 143 capacitors, 84 chips; imbalance ratio 3.32:1. |
| Training summary | No metrics log found; best epoch and losses correctly reported as unavailable. |
| Unanswerable question | Answered `not found in the data`. |

The retrieval-only query currently returns chunks without calling the LLM. Check the retrieved passage relevance in `outputs/demo_run.json` when reviewing a fresh run.

The tool test suite was reported passing: `python -m pytest` — **4 passed**. The successful RAG demo requires a valid Groq API key and a model available to that key.

## Remaining work before final submission

1. Implement and validate `dataset.py`, including image/box geometry tests for resize and affine transforms.
2. Implement `train.py` with a custom CNN, loss, manual loop, scheduler, early stopping, and TensorBoard or W&B logging.
3. Run training on CPU and produce `outputs/metrics.jsonl`; confirm that the auditor and dashboard display the curves.
4. Pin exact versions for all newly added dependencies and rerun setup/tests in a clean Python 3.13 environment.
5. Review the final demo log and push the finished project to a private GitHub repository; share access with the assignment reviewer.
