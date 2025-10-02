"""Index construction utilities for ingestion.

This module computes embeddings for document chunks and writes them to
the persistent vector store. It uses the configuration to determine
which vector store backend to use. Running this script or the
``pipeline.py`` module will ingest preprocessed chunks and build
an index.
"""


from utils.config_loader import get_value  # noqa: F401
from utils.openai_manager import get_embedding  # noqa: F401
from utils.azure_blob import upload_file  # noqa: F401
from ingestion.embedding import embed_chunks
from app.core.vector_store import get_vector_store


def index_chunks(chunks):
    """Compute embeddings and add them to the configured vector store.

    Parameters
    ----------
    chunks : list of dict
        Each dict must have ``text`` and ``metadata`` keys.

    Returns
    -------
    int
        Number of chunks successfully indexed.
    """
    import numpy as np  # Import inside function to avoid global dependency
    store = get_vector_store()
    # Build a set of existing hashes to avoid re-embedding identical chunks
    existing_hashes = set()
    for meta in getattr(store, "meta", []):
        h = meta.get("hash")
        if h:
            existing_hashes.add(h)
    # Filter out duplicates and annotate each new chunk with a hash
    import hashlib
    new_chunks = []
    skipped = 0
    for chunk in chunks:
        text = chunk.get("text", "")
        # Compute a stable hash of the text for deduplication
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if h in existing_hashes:
            skipped += 1
            continue
        # Attach hash to metadata
        meta = dict(chunk.get("metadata", {}))
        meta["hash"] = h
        new_chunks.append({"text": text, "metadata": meta})
        existing_hashes.add(h)
    # If duplicates were found we will log the number skipped after adding
    # embeddings. No action is required here other than maintaining the
    # skipped count.
    # Compute embeddings for new chunks only
    if not new_chunks:
        return 0
    embeddings, metadatas = embed_chunks(new_chunks)
    # If no embeddings were returned (e.g. fallback mode), skip adding
    if not hasattr(embeddings, "size") or embeddings.size == 0:
        return 0
    added = store.add_documents(embeddings, metadatas)
    if skipped > 0:
        import logging as _logging
        _logging.getLogger(__name__).info(
            "Skipped %s duplicate chunks during indexing", skipped
        )
    return added