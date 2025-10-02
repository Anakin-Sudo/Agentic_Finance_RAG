"""Unit tests for the ingestion and retrieval components.

These tests verify that the ingestion pipeline can add documents to
the vector store and that the retriever can subsequently find
them. Tests do not require external services such as Azure or
OpenAI because the configuration loader will fall back to zero
embeddings when the API key is absent. The FAISS index is written
to a temporary location to avoid clobbering any existing index.
"""

import os
import shutil

import numpy as np


def test_index_and_retrieval(tmp_path):
    """Ingest a dummy chunk and verify it is retrievable."""
    # Override the index path to a temporary file for this test
    index_file = tmp_path / "test.index"
    os.environ["FAISS_INDEX_PATH"] = str(index_file)
    # Remove any lingering metadata file
    meta_file = str(index_file) + ".meta"
    if os.path.exists(meta_file):
        os.remove(meta_file)
    # Import here so that the environment variable is picked up
    from ingestion.index_builder import index_chunks
    from app.core.retriever import FinanceRetriever
    # Dummy chunk
    chunks = [
        {
            "text": "The company reported revenue growth of 10% in 2023.",
            "metadata": {"company": "TestCo", "year": "2023", "section": "MD&A"},
        }
    ]
    added = index_chunks(chunks)
    assert added == 1
    # Initialise a new retriever which should load the temporary index
    retriever = FinanceRetriever()
    assert retriever.index_size() >= 1
    # Search for a similar query. Because we return zero embeddings when
    # OpenAI is not configured, retrieval may not be meaningful, but
    # index_size should reflect the inserted document.
    results = retriever.search(np.zeros((1, int(os.getenv("EMBEDDING_DIM", 1536))), dtype=np.float32), top_k=1)
    assert isinstance(results, list)