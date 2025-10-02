"""
Preprocessing helpers for document chunking and metadata enrichment.

The RAG system operates on fixed-size chunks of text to generate
embeddings. This module splits documents into overlapping windows and
propagates metadata to each chunk. Overlap between chunks helps
preserve context across boundaries.
"""

from __future__ import annotations

from typing import List, Dict, Any


def chunk_documents(docs: List[Dict[str, Any]], chunk_size: int = 512, overlap: int = 50) -> List[Dict[str, Any]]:
    """Split documents into overlapping chunks.

    Parameters
    ----------
    docs : list of dict
        Documents from ``pdf_ingest`` containing ``text`` and ``metadata``.
    chunk_size : int
        The number of tokens (approximate words) per chunk.
    overlap : int
        Number of tokens to overlap between consecutive chunks.

    Returns
    -------
    list of dict
        A list of chunk dictionaries with text and updated metadata.
    """
    chunks: List[Dict[str, Any]] = []
    for doc in docs:
        words = doc.get("text", "").split()
        i = 0
        while i < len(words):
            window = words[i:i + chunk_size]
            if not window:
                break
            text = " ".join(window)
            metadata = dict(doc.get("metadata", {}))
            metadata["chunk_start"] = i
            metadata["chunk_end"] = i + len(window)
            chunks.append({"text": text, "metadata": metadata})
            # Move forward by chunk_size minus overlap to create overlap
            i += max(chunk_size - overlap, 1)
    return chunks