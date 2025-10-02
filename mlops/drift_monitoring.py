"""
Drift monitoring for the RAG system.

This script is intended to be deployed as an Azure Function or run
periodically to measure changes in query patterns and embedding
distributions. It logs drift metrics to Azure Monitor and can
trigger retraining pipelines when thresholds are exceeded.

In this sample implementation the script calculates the average
cosine similarity between the embeddings of recent queries and a
baseline distribution. In a production setup you would fetch query
logs from your backend telemetry store and the baseline from a saved
reference embedding distribution. The results are sent to Azure
Monitor via the Azure SDK.
"""

import logging
import numpy as np

try:
    from azure.monitor.query import LogsQueryClient  # type: ignore
    from azure.identity import DefaultAzureCredential  # type: ignore
except ImportError:
    LogsQueryClient = None  # type: ignore
    DefaultAzureCredential = None  # type: ignore

from backend.app.services.agent import get_embedding
from backend.app.config import settings


logger = logging.getLogger(__name__)


def compute_query_drift(recent_queries: list[str], baseline_vectors: np.ndarray) -> float:
    """Compute the average cosine similarity drift against a baseline.

    Parameters
    ----------
    recent_queries : list of str
        The most recent user queries.
    baseline_vectors : np.ndarray
        A 2D array of shape (n_samples, embedding_dim) representing
        historical query embeddings.

    Returns
    -------
    float
        A drift metric between 0 and 1, where 0 means no similarity
        and 1 means identical distributions.
    """
    if len(recent_queries) == 0 or baseline_vectors.size == 0:
        return 0.0
    recent_vecs = np.vstack([get_embedding(q) for q in recent_queries])
    # Normalise vectors
    baseline_norm = baseline_vectors / np.linalg.norm(baseline_vectors, axis=1, keepdims=True)
    recent_norm = recent_vecs / np.linalg.norm(recent_vecs, axis=1, keepdims=True)
    # Compute cosine similarities for each recent query against the baseline mean
    baseline_mean = baseline_norm.mean(axis=0)
    cos_sims = recent_norm @ baseline_mean
    return float(cos_sims.mean())


def log_drift_to_azure(metric_value: float) -> None:
    """Send drift metric to Azure Monitor custom metrics namespace.

    If the Azure Monitor SDK isn't installed this function logs the
    metric locally instead.
    """
    if LogsQueryClient is None or DefaultAzureCredential is None:
        logger.info("Drift metric: %s", metric_value)
        return
    # Example of sending custom metrics. You must have configured
    # diagnostic settings and a Log Analytics workspace.
    credential = DefaultAzureCredential()
    client = LogsQueryClient(credential)
    # Here you would format the metric and send it via the client.
    # Placeholder implementation:
    logger.info("Would send drift metric %s to Azure Monitor.", metric_value)


if __name__ == "__main__":
    # Example usage: compute drift from dummy queries against a zero baseline
    recent = ["What is the revenue growth of Company A?", "Compare EPS of Company B and C."]
    baseline = np.zeros((10, settings.embedding_dim))
    drift = compute_query_drift(recent, baseline)
    log_drift_to_azure(drift)