"""Vector store abstractions for the RAG system.

This module defines an abstract base class for vector stores and
provides a concrete FAISS implementation. The vector store
implementation is chosen at runtime based on configuration.
"""

from __future__ import annotations

import abc
import logging
from typing import Any, Dict, List

import numpy as np

# Import configuration from the top‑level utils package. This avoids
# relative imports such as ``..utils`` and makes the vector store
# implementation independent of the ``app`` package layout.
from utils.config_loader import get_value

logger = logging.getLogger(__name__)


class VectorStore(abc.ABC):
    """Abstract base class for vector stores."""

    @abc.abstractmethod
    def add_documents(self, embeddings: np.ndarray, metadatas: List[Dict[str, Any]]) -> int:
        """Add a batch of vectors to the store.

        Concrete implementations must override this method. The number
        of documents added should be returned.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        """Return the metadata of the nearest neighbours to the query."""
        raise NotImplementedError

    @abc.abstractmethod
    def index_size(self) -> int:
        """Return the number of vectors stored."""
        raise NotImplementedError

    @abc.abstractmethod
    def persist(self) -> None:
        """Persist the store to disk."""
        raise NotImplementedError


class FAISSVectorStore(VectorStore):
    """FAISS implementation of the vector store interface."""

    def __init__(self) -> None:
        """Initialise the FAISS index and metadata storage.

        The index and metadata file paths are read from the
        configuration. If an existing index is found on disk it is
        loaded; otherwise a new index is created.
        """
        # ``get_value`` is imported from utils.config_loader at module scope.
        # Ensure the FAISS library is available
        try:
            import faiss  # type: ignore
        except ImportError as exc:
            raise ImportError("faiss library is required for FAISSVectorStore") from exc
        self._faiss = faiss
        self.index_path: str = get_value("faiss_index_path", "/data/faiss.index")
        self.metadata_path: str = f"{self.index_path}.meta"
        self.embedding_dim: int = int(get_value("embedding_dim", 1536))
        import os
        # Load existing index or create new
        if os.path.exists(self.index_path):
            self.index = self._faiss.read_index(self.index_path)
            try:
                import pickle
                with open(self.metadata_path, "rb") as f:
                    self.meta: List[Dict[str, Any]] = pickle.load(f)
            except Exception:
                self.meta = []
        else:
            self.index = self._faiss.IndexFlatL2(self.embedding_dim)
            self.meta = []

    def add_documents(self, embeddings: np.ndarray, metadatas: List[Dict[str, Any]]) -> int:
        """Add a batch of vectors and their metadata to the FAISS index.

        Parameters
        ----------
        embeddings : numpy.ndarray
            A 2D float array of shape (n_documents, embedding_dim).
        metadatas : list of dict
            Metadata corresponding to each embedding.

        Returns
        -------
        int
            Number of documents added.
        """
        if embeddings.size == 0:
            return 0
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype("float32")
        self.index.add(embeddings)
        self.meta.extend(metadatas)
        self.persist()
        return len(metadatas)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search for the nearest neighbours to the query vector.

        Parameters
        ----------
        query_embedding : numpy.ndarray
            A 1D or 2D float32 array representing the query.
        top_k : int
            Number of results to return.

        Returns
        -------
        list of dict
            List of metadata dicts for the nearest neighbours. If the
            index is empty an empty list is returned.
        """
        if len(self.meta) == 0:
            return []
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        if query_embedding.dtype != np.float32:
            query_embedding = query_embedding.astype("float32")
        distances, indices = self.index.search(query_embedding, top_k)
        results: List[Dict[str, Any]] = []
        for idx in indices[0]:
            if idx < len(self.meta):
                results.append(self.meta[idx])
        return results

    def index_size(self) -> int:
        """Return the number of vectors stored in the index."""
        return len(self.meta)

    def persist(self) -> None:
        """Persist the FAISS index and metadata to disk."""
        # Write the FAISS index
        self._faiss.write_index(self.index, self.index_path)
        import pickle
        with open(self.metadata_path, "wb") as f:
            pickle.dump(self.meta, f)
        logger.debug("Persisted FAISS index and metadata to %s", self.index_path)


def get_vector_store() -> VectorStore:
    """Instantiate the configured vector store.

    The type of vector store is determined by the ``vector_store_type``
    configuration key. Only ``faiss`` is currently supported. If an
    unsupported type is specified an exception is raised.
    """
    # Use the module‑level ``get_value`` imported from utils.config_loader
    store_type = str(get_value("vector_store_type", "faiss")).lower()
    if store_type == "faiss":
        return FAISSVectorStore()
    else:
        raise ValueError(f"Unsupported vector store type: {store_type}")