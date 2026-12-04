"""Streamlit interface for the PCB Dataset Health Auditor."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from llm_auditor import (
    DEFAULT_COCO_PATH,
    DEFAULT_METRICS_PATH,
    ask,
    bbox_area_stats,
    build_index,
    class_imbalance_report,
    load_audit_sources,
    load_coco,
    load_embedding_model,
    training_summary,
)


st.set_page_config(
    page_title="PCB Dataset Health Auditor",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)
load_dotenv()

SAMPLE_QUESTIONS = (
    "Is the dataset class-balanced?",
    "Find suspiciously small boxes",
    "Summarize training metrics",
    "How many images have no annotations?",
)


@st.cache_resource(show_spinner="Loading CPU embedding model…")
def cached_embedding_model() -> Any:
    """Share one CPU embedding model across Streamlit reruns."""
    return load_embedding_model()


@st.cache_resource(show_spinner="Preparing the local search index…")
def cached_vector_store(coco_path: str, metrics_path: str) -> Any:
    """Share the persistent vector store across Streamlit reruns."""
    return build_index(
        coco_path,
        metrics_path,
        embedding_model=cached_embedding_model(),
    )


def _render_answer(result: dict[str, Any]) -> None:
    st.markdown(result.get("answer", "No answer returned."))
    chunks = result.get("retrieved_chunks", [])
    with st.expander(f"Retrieved chunks ({len(chunks)})"):
        if not chunks:
            st.caption("No chunks were retrieved.")
        for chunk in chunks:
            st.markdown(
                f"**{chunk.get('chunk_id', 'unknown')}** · score "
                f"`{float(chunk.get('score', 0.0)):.4f}`"
            )
            st.write(chunk.get("text", ""))
    calls = result.get("tool_calls", [])
    with st.expander(f"Tool calls ({len(calls)})"):
        if not calls:
            st.caption("No tools were called for this answer.")
        for call in calls:
            st.markdown(f"**{call.get('name', 'unknown')}**")
            st.code(
                json.dumps(
                    {
                        "arguments": call.get("arguments", {}),
                        "result": call.get("result"),
                    },
                    indent=2,
                    default=str,
                ),
                language="json",
            )


def _load_page_data(coco_path: str, metrics_path: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    coco = load_coco(coco_path)
    sources = load_audit_sources(coco_path, metrics_path)
    return coco, sources["metrics"]


def _show_overview(coco: dict[str, Any], metrics: list[dict[str, Any]]) -> None:
    annotations = coco.get("annotations", [])
    images = coco.get("images", [])
    distribution = class_imbalance_report(coco=coco)
    ratio = distribution.get("imbalance_ratio")

    cards = st.columns(4)
    cards[0].metric("Images", f"{len(images):,}")
    cards[1].metric("Annotations", f"{len(annotations):,}")
    cards[2].metric("Classes", f"{len(coco.get('categories', [])):,}")
    cards[3].metric(
        "Imbalance ratio",
        f"{ratio:.2f}:1" if ratio is not None else "N/A",
        help=distribution.get("verdict", "No class distribution available."),
    )

    first_row = st.columns(2, gap="large")
    with first_row[0]:
        st.markdown("#### Class distribution")
        class_rows = distribution["classes"]
        if class_rows:
            chart_data = pd.DataFrame(
                [
                    {"Class": label, "Annotations": row["count"]}
                    for label, row in class_rows.items()
                ]
            )
            chart = px.bar(
                chart_data,
                x="Class",
                y="Annotations",
                color="Class",
                text="Annotations",
                template="plotly_dark",
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            chart.update_layout(showlegend=False, height=340, margin=dict(t=20, b=20))
            st.plotly_chart(chart, use_container_width=True)
        else:
            st.info("No annotations are available for the class chart.")

    with first_row[1]:
        st.markdown("#### Bounding box area")
        area_report = bbox_area_stats(coco=coco)
        if area_report["count"]:
            area_values = [
                float(annotation["bbox"][2]) * float(annotation["bbox"][3])
                for annotation in annotations
                if len(annotation.get("bbox", [])) >= 4
            ]
            histogram = px.histogram(
                x=area_values,
                nbins=36,
                log_x=True,
                labels={"x": "Area (px², log scale)", "y": "Boxes"},
                template="plotly_dark",
                color_discrete_sequence=["#36CFC9"],
            )
            histogram.update_layout(height=340, margin=dict(t=20, b=20))
            st.plotly_chart(histogram, use_container_width=True)
        else:
            st.info("No bounding box areas are available for the histogram.")

    st.markdown("#### Training losses")
    if metrics:
        loss_rows = [
            {
                "Epoch": item.get("epoch"),
                "Training loss": item.get("train_loss"),
                "Validation loss": item.get("val_loss"),
            }
            for item in metrics
        ]
        loss_frame = pd.DataFrame(loss_rows).dropna(
            subset=["Training loss", "Validation loss"], how="all"
        )
        if not loss_frame.empty:
            loss_chart = px.line(
                loss_frame,
                x="Epoch",
                y=["Training loss", "Validation loss"],
                markers=True,
                template="plotly_dark",
                color_discrete_sequence=["#36CFC9", "#FFB86B"],
            )
            loss_chart.update_layout(height=320, margin=dict(t=20, b=20))
            st.plotly_chart(loss_chart, use_container_width=True)
        else:
            st.info("The metrics log has no training or validation loss values.")
    else:
        st.info("No metrics log found. Training loss curves will appear when metrics.jsonl exists.")


def _answer_question(
    question: str,
    coco_path: str,
    metrics_path: str,
    top_k: int,
    rerank: bool,
    model_name: str,
) -> None:
    os.environ["GROQ_MODEL"] = model_name
    try:
        with st.spinner("Searching the dataset and preparing an answer…"):
            embedding_model = cached_embedding_model()
            vector_store = cached_vector_store(coco_path, metrics_path)
            result = ask(
                question,
                coco_path=coco_path,
                metrics_path=metrics_path,
                vector_store=vector_store,
                rerank=rerank,
                top_k=top_k,
                embedding_model=embedding_model,
            )
        st.session_state.chat_history.append(
            {"role": "user", "content": question}
        )
        st.session_state.chat_history.append(
            {"role": "assistant", "content": result}
        )
    except Exception as error:
        st.error(f"Could not answer this question: {error}")


def main() -> None:
    st.title("PCB Dataset Health Auditor")
    st.caption("Inspect annotations, review training health, and ask grounded questions.")

    with st.sidebar:
        st.markdown("### Data sources")
        coco_path = st.text_input("COCO annotations", str(DEFAULT_COCO_PATH))
        metrics_path = st.text_input("Training metrics", str(DEFAULT_METRICS_PATH))
        top_k = st.slider("Retrieved chunks", min_value=1, max_value=12, value=6)
        rerank = st.toggle("Cross-encoder reranking", value=False)
        model_name = st.text_input(
            "Groq model", os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        )
        if st.button("Re-ingest", type="primary", use_container_width=True):
            cached_vector_store.clear()
            try:
                with st.spinner("Re-ingesting source files…"):
                    cached_vector_store(coco_path, metrics_path)
                st.success("Index is ready.")
            except Exception as error:
                st.error(f"Could not ingest the source files: {error}")

        if not os.getenv("GROQ_API_KEY"):
            st.warning("GROQ_API_KEY is missing. Add it to .env to ask questions.")
        if not Path(metrics_path).is_file():
            st.warning("Metrics file is missing. Training metrics will be reported as unavailable.")

    try:
        coco, metrics = _load_page_data(coco_path, metrics_path)
    except Exception as error:
        st.error(f"Could not load the COCO dataset: {error}")
        st.stop()

    _show_overview(coco, metrics)
    st.divider()
    st.markdown("### Ask the auditor")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None

    button_columns = st.columns(4, gap="small")
    for index, question in enumerate(SAMPLE_QUESTIONS):
        if button_columns[index].button(question, use_container_width=True):
            st.session_state.pending_question = question

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                _render_answer(message["content"])
            else:
                st.markdown(message["content"])

    typed_question = st.chat_input("Ask about classes, boxes, images, or training")
    question = typed_question or st.session_state.pending_question
    if question:
        st.session_state.pending_question = None
        _answer_question(
            question,
            coco_path,
            metrics_path,
            top_k,
            rerank,
            model_name,
        )
        st.rerun()


if __name__ == "__main__":
    main()
