"""Health and status endpoints.

This router provides a simple health check endpoint which reports
basic system status information such as the size of the vector index
and the timestamp of the last successful ingestion. In a production
deployment you might expand this to include memory usage, uptime or
other diagnostics.
"""

from __future__ import annotations

from datetime import datetime
from fastapi import APIRouter

from ...core.retriever import FinanceRetriever

router = APIRouter()

_retriever = FinanceRetriever()


@router.get("/")
async def health_check() -> dict:
    """Return basic health information about the service."""
    # In a real system you might compute the last ingestion timestamp
    # from a persisted store. Here we just report the current time.
    return {
        "status": "ok",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "index_size": _retriever.index_size(),
    }