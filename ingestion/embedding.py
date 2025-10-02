"""Embedding helpers for ingestion.

This module provides functions to compute embeddings for text chunks
using the configured embedding model. It leverages the
``utils.openai_manager`` module to interact with OpenAI and falls
back to zero vectors when embeddings cannot be computed.
"""

# We import directly from the top-level utils package. Avoid relative
# imports here because ``ingestion`` is a top-level package.
from utils.openai_manager import get_embedding


def embed_chunks(chunks):
    """Compute embeddings for a list of text chunks.

    Parameters
    ----------
    chunks : list of dict
        Each dict must contain keys ``text`` and ``metadata``.

    Returns
    -------
    tuple
        A tuple of (embeddings array, metadatas) where the embeddings
        array has shape (n_chunks, embedding_dim) and metadatas is a
        list of dicts with the original metadata plus the text.
    """
    import numpy as np
    embeddings = []
    metadatas = []
    for chunk in chunks:
        text = chunk.get("text", "")
        emb = get_embedding(text)
        embeddings.append(emb)
        meta = dict(chunk.get("metadata", {}))
        meta["text"] = text
        metadatas.append(meta)
    if embeddings:
        return np.vstack(embeddings).astype("float32"), metadatas
    else:
        return np.empty((0, 0), dtype=np.float32), metadatas