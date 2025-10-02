"""Retrieval component for the RAG system.

This module wraps a configurable vector store backend. It exposes
methods for adding documents and searching by query embeddings. The
underlying implementation (FAISS, Azure Cognitive Search, etc.) is
selected at runtime via the configuration.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from .vector_store import get_vector_store, VectorStore


class FinanceRetriever:
    """Retrieval helper built on top of a configurable vector store."""

    def __init__(self) -> None:
        self.store: VectorStore = get_vector_store()

    def add_documents(self, embeddings: np.ndarray, metadatas: List[Dict[str, Any]]) -> int:
        """Add a batch of documents to the vector store."""
        return self.store.add_documents(embeddings, metadatas)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search the vector store for nearest neighbours."""
        return self.store.search(query_embedding, top_k)

    def index_size(self) -> int:
        """Return the number of vectors stored."""
        return self.store.index_size()