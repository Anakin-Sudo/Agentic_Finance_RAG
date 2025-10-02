"""Ingestion pipeline package for Agentic Finance RAG.

This package contains scripts and helpers to ingest raw financial
documents, preprocess them into chunks, compute embeddings and
write them into the configured vector store. Use the
``ingestion/pipeline.py`` module to run an end‑to‑end ingestion
job.
"""

__all__ = [
    "pipeline",
    "embedding",
    "index_builder",
    "pdf_ingest",
    "preprocess",
    "sec_ingest",
]