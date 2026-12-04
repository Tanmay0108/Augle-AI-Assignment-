"""Agentic RAG auditor for COCO PCB annotations and optional epoch metrics."""

from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_COCO_PATH = Path("outputs/annotations.json")
DEFAULT_METRICS_PATH = Path("outputs/metrics.jsonl")
VECTOR_PATH = Path("outputs/vector_store")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
LEGACY_GROQ_MODEL = "llama-3.3-70b-versatile"


def configured_groq_model() -> str:
    """Return the configured model, replacing the retired default if present."""
    model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    return DEFAULT_GROQ_MODEL if model == LEGACY_GROQ_MODEL else model


def _source_hash(coco_path: Path, metrics_path: Path) -> str:
    digest = hashlib.sha256()
    for path in (coco_path, metrics_path):
        digest.update(str(path.resolve()).encode())
        if path.exists():
            digest.update(path.read_bytes())
        else:
            digest.update(b"<missing>")
    return digest.hexdigest()


def load_coco(coco_path: str | Path = DEFAULT_COCO_PATH) -> dict[str, Any]:
    """Load the COCO annotation file."""
    with Path(coco_path).open(encoding="utf-8") as file:
        return json.load(file)


def _load_metrics(metrics_path: Path) -> list[dict[str, Any]]:
    if not metrics_path.exists():
        return []
    metrics = []
    with metrics_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if line.strip():
                try:
                    metrics.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid metrics JSON on line {line_number}.") from error
    return metrics


def _document(text: str, doc_type: str, source: str) -> dict[str, Any]:
    return {"text": text, "metadata": {"doc_type": doc_type, "source": source}}


def load_audit_sources(
    coco_path: str | Path = DEFAULT_COCO_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
) -> dict[str, Any]:
    """Load input files and create overview, category, image, and epoch documents."""
    coco_file, metrics_file = Path(coco_path), Path(metrics_path)
    coco = load_coco(coco_file)
    metrics = _load_metrics(metrics_file)
    categories = {item["id"]: item["name"] for item in coco.get("categories", [])}
    images = {item["id"]: item for item in coco.get("images", [])}
    annotations = coco.get("annotations", [])
    grouped: dict[int, list[dict[str, Any]]] = {key: [] for key in categories}
    for annotation in annotations:
        grouped.setdefault(annotation.get("category_id"), []).append(annotation)

    overview = (
        f"Dataset overview: {len(images)} images, {len(annotations)} annotations, "
        f"{len(categories)} categories. Category counts: "
        + ", ".join(f"{categories.get(key, key)} {len(value)}" for key, value in grouped.items())
        + ". Bounding boxes use [x, y, width, height] in pixels; area is in square pixels."
    )
    documents = [_document(overview, "dataset_overview", str(coco_file))]

    for category_id, name in categories.items():
        selected = grouped.get(category_id, [])
        areas = [
            float(item.get("bbox", [0, 0, 0, 0])[2])
            * float(item.get("bbox", [0, 0, 0, 0])[3])
            for item in selected
        ]
        share = len(selected) / len(annotations) if annotations else 0.0
        stats = (
            "area stats in px^2: "
            f"min {min(areas):.2f}, max {max(areas):.2f}, "
            f"mean {statistics.mean(areas):.2f}, "
            f"median {statistics.median(areas):.2f}, "
            f"p5 {np.percentile(areas, 5):.2f}, "
            f"p95 {np.percentile(areas, 95):.2f}"
            if areas else "no bounding box areas"
        )
        text = f"Category {name} (id {category_id}): {len(selected)} annotations ({share:.2%} of all annotations); {stats}."
        documents.append(_document(text, "category", str(coco_file)))

    image_rows: list[str] = []
    for image in sorted(coco.get("images", []), key=lambda item: item.get("id", 0)):
        image_annotations = [item for item in annotations if item.get("image_id") == image.get("id")]
        counts = Counter(categories.get(item.get("category_id"), str(item.get("category_id"))) for item in image_annotations)
        count_text = ", ".join(f"{name}: {count}" for name, count in sorted(counts.items())) or "no annotations"
        image_rows.append(
            f"Image {image.get('id')} {image.get('file_name')}: {image.get('width')}x{image.get('height')} pixels; "
            f"{len(image_annotations)} annotations ({count_text})."
        )
    for offset in range(0, len(image_rows), 10):
        documents.append(_document("Per-image summaries:\n" + "\n".join(image_rows[offset:offset + 10]), "image_summaries", str(coco_file)))

    if metrics:
        for metric in metrics:
            documents.append(_document(f"Training epoch: {json.dumps(metric, sort_keys=True)}", "training_epoch", str(metrics_file)))
        best = max(metrics, key=lambda item: float(item.get("val_f1", float("-inf"))))
        summary = f"Training overview: {len(metrics)} epochs; best validation F1 at epoch {best.get('epoch')} (val_f1 {best.get('val_f1')})."
    else:
        summary = f"Training overview: no metrics log found at {metrics_file}; training metrics are not available."
    documents.append(_document(summary, "training_overview", str(metrics_file)))
    return {"coco": coco, "metrics": metrics, "documents": documents, "source_hash": _source_hash(coco_file, metrics_file)}


def chunk_documents(sources: dict[str, Any]) -> list[dict[str, Any]]:
    """Split source documents with the configured recursive text splitter."""
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError as error:
        raise ImportError("Install langchain-text-splitters to build the auditor index.") from error
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80, separators=["\n\n", "\n", ". ", " "])
    chunks: list[dict[str, Any]] = []
    for document in sources["documents"]:
        pieces = splitter.split_text(document["text"])
        for index, text in enumerate(pieces):
            identity = f"{sources['source_hash']}:{document['metadata']['doc_type']}:{document['metadata']['source']}:{index}:{text}"
            chunk_id = hashlib.sha256(identity.encode()).hexdigest()[:24]
            chunks.append({"chunk_id": chunk_id, "text": text, "metadata": dict(document["metadata"])})
    return chunks


class NumpyCosineStore:
    """Minimal persistent cosine store used when ChromaDB is unavailable."""

    def __init__(self, path: Path, chunks: list[dict[str, Any]], embeddings: np.ndarray, source_hash: str):
        self.path, self.chunks, self.embeddings, self.source_hash = path, chunks, embeddings, source_hash

    def query(self, embedding: np.ndarray, n_results: int) -> list[dict[str, Any]]:
        scores = self.embeddings @ embedding.reshape(-1)
        indexes = np.argsort(scores)[::-1][:n_results]
        return [{**self.chunks[int(index)], "score": float(scores[index])} for index in indexes]


class ChromaCosineStore:
    """Adapter that exposes the same query interface as the NumPy store."""

    def __init__(self, collection: Any):
        self.collection = collection

    def query(self, embedding: np.ndarray, n_results: int) -> list[dict[str, Any]]:
        result = self.collection.query(query_embeddings=[embedding.tolist()], n_results=n_results, include=["documents", "metadatas", "distances"])
        rows = []
        for index, chunk_id in enumerate(result["ids"][0]):
            rows.append({"chunk_id": chunk_id, "text": result["documents"][0][index], "metadata": result["metadatas"][0][index], "score": 1.0 - float(result["distances"][0][index])})
        return rows


@lru_cache(maxsize=1)
def _embedder() -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise ImportError("Install sentence-transformers to embed auditor documents.") from error
    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


def load_embedding_model() -> Any:
    """Load the configured sentence-transformer on CPU."""
    return _embedder()


def build_vector_store(
    chunks: list[dict[str, Any]],
    path: str | Path = VECTOR_PATH,
    source_hash: str = "",
    embedding_model: Any | None = None,
) -> Any:
    """Build or reuse the persistent Chroma or NumPy index."""
    store_path = Path(path)
    store_path.mkdir(parents=True, exist_ok=True)
    metadata_path = store_path / "index.json"
    if metadata_path.exists():
        try:
            saved = json.loads(metadata_path.read_text(encoding="utf-8"))
            if saved.get("source_hash") == source_hash and saved.get("backend") == "numpy":
                matrix = np.load(store_path / "embeddings.npy")
                return NumpyCosineStore(store_path, saved["chunks"], matrix, source_hash)
            if saved.get("source_hash") == source_hash and saved.get("backend") == "chroma":
                import chromadb
                client = chromadb.PersistentClient(path=str(store_path / "chroma"))
                return ChromaCosineStore(client.get_collection("pcb_auditor"))
        except Exception:
            pass

    model = embedding_model if embedding_model is not None else _embedder()
    texts = [chunk["text"] for chunk in chunks]
    embeddings = np.asarray(model.encode(texts, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
    try:
        import chromadb
    except Exception:
        np.save(store_path / "embeddings.npy", embeddings)
        metadata_path.write_text(json.dumps({"source_hash": source_hash, "backend": "numpy", "chunks": chunks}), encoding="utf-8")
        return NumpyCosineStore(store_path, chunks, embeddings, source_hash)

    chroma_path = store_path / "chroma"
    client = chromadb.PersistentClient(path=str(chroma_path))
    try:
        client.delete_collection("pcb_auditor")
    except Exception:
        pass
    collection = client.create_collection("pcb_auditor", metadata={"hnsw:space": "cosine"})
    for offset in range(0, len(chunks), 500):
        batch = chunks[offset:offset + 500]
        collection.add(ids=[item["chunk_id"] for item in batch], documents=[item["text"] for item in batch], metadatas=[item["metadata"] for item in batch], embeddings=embeddings[offset:offset + 500].tolist())
    metadata_path.write_text(json.dumps({"source_hash": source_hash, "backend": "chroma"}), encoding="utf-8")
    return ChromaCosineStore(collection)


def build_index(
    coco_path: str | Path = DEFAULT_COCO_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
    vector_path: str | Path = VECTOR_PATH,
    embedding_model: Any | None = None,
) -> Any:
    """Load sources, chunk them, and create or reuse the vector index."""
    sources = load_audit_sources(coco_path, metrics_path)
    return build_vector_store(
        chunk_documents(sources), vector_path, sources["source_hash"], embedding_model
    )


def retrieve_context(
    query: str,
    vector_store: Any,
    top_k: int = 6,
    rerank: bool = False,
    embedding_model: Any | None = None,
) -> list[dict[str, Any]]:
    """Retrieve dense matches and optionally rerank them with a cross-encoder."""
    model = embedding_model if embedding_model is not None else _embedder()
    query_embedding = np.asarray(model.encode(QUERY_PREFIX + query, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
    results = vector_store.query(query_embedding, max(top_k, 20) if rerank else top_k)
    if rerank and results:
        from sentence_transformers import CrossEncoder
        reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")
        scores = reranker.predict([(query, item["text"]) for item in results])
        for item, score in zip(results, scores):
            item["score"] = float(score)
        results.sort(key=lambda item: item["score"], reverse=True)
    return results[:top_k]


def find_small_boxes(max_relative_area: float = 0.005, category: str | None = None, *, coco_path: str | Path = DEFAULT_COCO_PATH, coco: dict[str, Any] | None = None) -> dict[str, Any]:
    """Count boxes below a relative image-area threshold and return ten smallest."""
    data = coco if coco is not None else load_coco(coco_path)
    images = {item["id"]: item for item in data.get("images", [])}
    categories = {item["id"]: item["name"] for item in data.get("categories", [])}
    selected = []
    for annotation in data.get("annotations", []):
        label = categories.get(annotation.get("category_id"), "unknown")
        if category and label.casefold() != category.casefold():
            continue
        image = images.get(annotation.get("image_id"), {})
        bbox = annotation.get("bbox", [0, 0, 0, 0])
        width, height = float(bbox[2]), float(bbox[3])
        area = width * height
        image_area = float(image.get("width", 0)) * float(image.get("height", 0))
        relative_area = area / image_area if image_area else 0.0
        if relative_area <= max_relative_area:
            selected.append({"annotation_id": annotation.get("id"), "file_name": image.get("file_name"), "category": label, "w": width, "h": height, "area": area, "relative_area": relative_area})
    total = len(data.get("annotations", []))
    selected.sort(key=lambda item: item["area"])
    return {"count": len(selected), "share_of_all_boxes": len(selected) / total if total else 0.0, "threshold": max_relative_area, "category_filter": category, "smallest": selected[:10]}


def class_imbalance_report(coco_path: str | Path = DEFAULT_COCO_PATH, *, coco: dict[str, Any] | None = None) -> dict[str, Any]:
    """Report category counts, percentages, imbalance ratio, and verdict."""
    data = coco if coco is not None else load_coco(coco_path)
    names = {item["id"]: item["name"] for item in data.get("categories", [])}
    counts = Counter(names.get(item.get("category_id"), str(item.get("category_id"))) for item in data.get("annotations", []))
    total = sum(counts.values())
    rows = {name: {"count": count, "percentage": count / total * 100 if total else 0.0} for name, count in sorted(counts.items())}
    if not counts:
        return {"classes": rows, "imbalance_ratio": None, "most_common": None, "least_common": None, "verdict": "No annotations are available to assess class balance."}
    most, least = max(counts, key=counts.get), min(counts, key=counts.get)
    ratio = counts[most] / counts[least] if counts[least] else None
    verdict = f"Class imbalance ratio is {ratio:.2f}:1 ({most} vs {least}); " + ("class distribution is substantially imbalanced." if ratio is not None and ratio >= 3 else "class distribution is not severely imbalanced.")
    return {"classes": rows, "imbalance_ratio": ratio, "most_common": most, "least_common": least, "verdict": verdict}


def images_without_annotations(
    coco_path: str | Path = DEFAULT_COCO_PATH,
    *,
    coco: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Count COCO images that have no linked annotation records."""
    data = coco if coco is not None else load_coco(coco_path)
    annotated_ids = {item.get("image_id") for item in data.get("annotations", [])}
    empty_images = [
        item
        for item in data.get("images", [])
        if item.get("id") not in annotated_ids
    ]
    return {
        "count": len(empty_images),
        "image_ids": [item.get("id") for item in empty_images],
        "file_names": [item.get("file_name") for item in empty_images],
    }


def bbox_area_stats(category: str | None = None, *, coco_path: str | Path = DEFAULT_COCO_PATH, coco: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute pixel-square bbox area distribution, optionally for one class."""
    data = coco if coco is not None else load_coco(coco_path)
    names = {item["id"]: item["name"] for item in data.get("categories", [])}
    areas = []
    for item in data.get("annotations", []):
        if category and names.get(item.get("category_id"), "").casefold() != category.casefold():
            continue
        box = item.get("bbox", [0, 0, 0, 0])
        areas.append(float(box[2]) * float(box[3]))
    if not areas:
        return {"count": 0, "category": category, "min": None, "max": None, "mean": None, "median": None, "p5": None, "p95": None}
    return {"count": len(areas), "category": category, "min": min(areas), "max": max(areas), "mean": statistics.mean(areas), "median": statistics.median(areas), "p5": float(np.percentile(areas, 5)), "p95": float(np.percentile(areas, 95))}


def training_summary(metrics_path: str | Path = DEFAULT_METRICS_PATH) -> dict[str, Any]:
    """Summarize the best validation epoch, final losses, and divergence."""
    metrics = _load_metrics(Path(metrics_path))
    if not metrics:
        return {"available": False, "message": f"No metrics log found at {metrics_path}; training metrics are not available."}
    best = max(metrics, key=lambda item: float(item.get("val_f1", float("-inf"))))
    final = metrics[-1]
    train_loss, val_loss = final.get("train_loss"), final.get("val_loss")
    diverged = train_loss is not None and val_loss is not None and float(val_loss) > float(train_loss)
    return {"available": True, "best_epoch": best.get("epoch"), "best_val_f1": best.get("val_f1"), "final_epoch": final.get("epoch"), "final_train_loss": train_loss, "final_val_loss": val_loss, "divergence_check": "validation loss exceeds training loss" if diverged else "no validation-over-training loss divergence detected"}


def compute_bbox_area_stats(
    coco_path: str | Path = DEFAULT_COCO_PATH,
    small_area_threshold: float | None = None,
) -> dict[str, Any]:
    """Compatibility wrapper for the original skeleton's public function."""
    result = bbox_area_stats(coco_path=coco_path)
    if small_area_threshold is not None and result["count"]:
        result["below_small_area_threshold"] = sum(
            float(item["bbox"][2]) * float(item["bbox"][3]) < small_area_threshold
            for item in load_coco(coco_path).get("annotations", [])
        )
    return result


def compute_class_distribution(coco_path: str | Path = DEFAULT_COCO_PATH) -> dict[str, Any]:
    """Compatibility wrapper for the original skeleton's public function."""
    return class_imbalance_report(coco_path=coco_path)


TOOL_SCHEMAS = [
    {"type": "function", "function": {"name": "find_small_boxes", "description": "Count small relative-area boxes and list the ten smallest.", "parameters": {"type": "object", "properties": {"max_relative_area": {"type": "number", "default": 0.005}, "category": {"type": ["string", "null"]}}, "required": []}}},
    {"type": "function", "function": {"name": "class_imbalance_report", "description": "Compute per-class counts, percentages, imbalance ratio and verdict.", "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "bbox_area_stats", "description": "Compute bbox area distribution statistics.", "parameters": {"type": "object", "properties": {"category": {"type": ["string", "null"]}}, "required": []}}},
    {"type": "function", "function": {"name": "training_summary", "description": "Summarize metrics log or report its absence.", "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "images_without_annotations", "description": "Count images that have no annotations.", "parameters": {"type": "object", "properties": {}, "required": []}}},
]


def _dispatch_tool(name: str, arguments: dict[str, Any], coco: dict[str, Any], metrics_path: Path) -> Any:
    if name == "find_small_boxes":
        return find_small_boxes(max_relative_area=float(arguments.get("max_relative_area", 0.005)), category=arguments.get("category"), coco=coco)
    if name == "class_imbalance_report":
        return class_imbalance_report(coco=coco)
    if name == "images_without_annotations":
        return images_without_annotations(coco=coco)
    if name == "bbox_area_stats":
        return bbox_area_stats(category=arguments.get("category"), coco=coco)
    if name == "training_summary":
        return training_summary(metrics_path)
    raise ValueError(f"Unknown tool: {name}")


def ask(
    question: str,
    coco_path: str | Path = DEFAULT_COCO_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
    vector_store: Any | None = None,
    rerank: bool = False,
    top_k: int = 6,
    embedding_model: Any | None = None,
) -> dict[str, Any]:
    """Answer a question using retrieved evidence and Groq native tool calls."""
    started = time.perf_counter()
    coco_file, metrics_file = Path(coco_path), Path(metrics_path)
    store = vector_store if vector_store is not None else build_index(
        coco_file, metrics_file, embedding_model=embedding_model
    )
    retrieved = retrieve_context(
        question,
        store,
        top_k=top_k,
        rerank=rerank,
        embedding_model=embedding_model,
    )
    context = "\n\n".join(f"[{item['chunk_id']}] {item['text']}" for item in retrieved)
    messages: list[dict[str, Any]] = [{"role": "system", "content": "Answer ONLY from retrieved chunks and tool outputs. Cite chunk_ids for retrieved claims. Never do arithmetic yourself; use tools for calculations. If evidence is missing, say exactly 'not found in the data'."}, {"role": "user", "content": f"Retrieved evidence:\n{context}\n\nQuestion: {question}"}]
    tool_calls: list[dict[str, Any]] = []
    try:
        from dotenv import load_dotenv
        load_dotenv()
        from groq import Groq
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        model = configured_groq_model()
        for _ in range(4):
            response = client.chat.completions.create(model=model, messages=messages, temperature=0, tools=TOOL_SCHEMAS, tool_choice="auto")
            message = response.choices[0].message
            if not message.tool_calls:
                answer = message.content or "not found in the data"
                break
            messages.append({"role": "assistant", "content": message.content, "tool_calls": [call.model_dump() for call in message.tool_calls]})
            for call in message.tool_calls:
                name = call.function.name
                arguments: dict[str, Any] = {}
                try:
                    arguments = json.loads(call.function.arguments or "{}")
                    if not isinstance(arguments, dict):
                        raise ValueError("Tool arguments must be a JSON object.")
                    result = _dispatch_tool(name, arguments, load_coco(coco_file), metrics_file)
                except Exception as error:
                    result = {"error": str(error)}
                tool_calls.append({"name": name, "arguments": arguments, "result": result})
                messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result, default=str)})
        else:
            answer = "Tool call limit reached. " + ("Evidence: " + ", ".join(item["chunk_id"] for item in retrieved) if retrieved else "not found in the data")
    except (ImportError, Exception) as error:
        answer = f"LLM unavailable ({error}). Retrieved evidence: " + (", ".join(item["chunk_id"] for item in retrieved) if retrieved else "not found in the data")
    return {"answer": answer, "retrieved_chunks": [{"text": item["text"], "chunk_id": item["chunk_id"], "score": item["score"]} for item in retrieved], "tool_calls": tool_calls, "latency_s": time.perf_counter() - started}


def _demo(coco_path: Path, metrics_path: Path, rerank: bool) -> list[dict[str, Any]]:
    store = build_index(coco_path, metrics_path)
    queries = [
        "Dataset overview: total images, total annotations, category count, and category counts.",
        "Find boxes that cover at most 0.5 percent of their image.",
        "Report class imbalance across categories.",
        "Summarize training metrics and the best epoch.",
        "What camera model took these images?",
    ]
    results = []
    for index, query in enumerate(queries):
        if index == 0:
            result = {"answer": "Retrieval-only evidence returned; no LLM or tools invoked.", "retrieved_chunks": retrieve_context(query, store, rerank=rerank), "tool_calls": [], "latency_s": 0.0}
            result["retrieved_chunks"] = [{"text": item["text"], "chunk_id": item["chunk_id"], "score": item["score"]} for item in result["retrieved_chunks"]]
        else:
            result = ask(query, coco_path, metrics_path, store, rerank)
        results.append({"query": query, **result})
    output = Path("outputs")
    output.mkdir(exist_ok=True)
    (output / "demo_run.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    (output / "demo_run.log").write_text("\n\n".join(f"Q: {item['query']}\nA: {item['answer']}\nTools: {json.dumps(item['tool_calls'], default=str)}" for item in results), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", type=Path, default=DEFAULT_COCO_PATH)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--ingest", action="store_true")
    parser.add_argument("--ask", dest="question")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--rerank", action="store_true")
    args = parser.parse_args()
    if args.ingest or args.demo or args.question:
        store = build_index(args.coco, args.metrics)
        print(f"Index ready: {len(load_audit_sources(args.coco, args.metrics)['documents'])} source documents.")
        if args.question:
            print(json.dumps(ask(args.question, args.coco, args.metrics, store, args.rerank), indent=2, default=str))
        if args.demo:
            print(json.dumps(_demo(args.coco, args.metrics, args.rerank), indent=2, default=str))


if __name__ == "__main__":
    main()
