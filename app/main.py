"""Entry point for the FastAPI application.

This module creates the FastAPI app, sets up routes and performs any
initialisation required on startup, such as downloading the latest
vector index from Azure Blob Storage. Configuration values are
loaded via the utilities in ``utils.config_loader``.
"""

from pathlib import Path
import logging
import asyncio

from fastapi import FastAPI

from .api import api_router
from utils.config_loader import get_value
from utils.azure_blob import download_file

logger = logging.getLogger(__name__)


def _ensure_index_exists():
    """Ensure the vector index file exists locally.

    If the configured index file does not exist this function attempts
    to download it from Azure Blob Storage using the base filename as
    the blob name. If the download fails a warning is logged. New
    deployments may not have an index yet; in that case the vector
    store will create an empty index on first use.
    """
    index_path = Path(get_value("faiss_index_path", "/data/faiss.index"))
    if index_path.exists():
        return
    blob_name = index_path.name
    meta_blob_name = f"{blob_name}.meta"
    ok_index = download_file(blob_name, str(index_path))
    ok_meta = download_file(meta_blob_name, f"{str(index_path)}.meta")
    if not ok_index:
        logger.warning(
            "No existing index found locally and download failed; starting with empty index."
        )
    else:
        logger.info("Downloaded index files from Azure Blob.")


def create_app():
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Agentic Finance RAG",
        version="1.0.0",
        description="Retrieval‑augmented generation system for financial analysis.",
    )

    @app.on_event("startup")
    async def startup():
        # Ensure index exists before handling requests
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, _ensure_index_exists)

    app.include_router(api_router)
    return app


app = create_app()
