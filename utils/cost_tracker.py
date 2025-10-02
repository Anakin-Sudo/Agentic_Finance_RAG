"""Cost tracking utilities for FinOps monitoring.

This module maintains counters for token usage across embeddings and
completions and exposes functions to compute estimated costs based on
configurable pricing. Costs and usage can be logged to MLflow via
``mlops.mlflow_logger``. All counters are global to the process and
should be reset at the beginning of each ingestion or serving session
if isolation is required.
"""

from __future__ import annotations

from typing import Dict, Any

from utils.config_loader import get_value

try:
    # mlflow_logger is only imported when logging is requested to
    # avoid circular imports when used by the ingestion pipeline.
    from mlops.mlflow_logger import log_metrics  # type: ignore
except Exception:
    log_metrics = None  # type: ignore

__all__ = [
    "add_embedding_tokens",
    "add_completion_tokens",
    "embedding_tokens",
    "completion_tokens",
    "embedding_cost",
    "completion_cost",
    "total_cost",
    "reset",
    "log_costs",
    "get_cost_metrics",
]

# Global token counters. These values accumulate across calls to
# embeddings and completions. They are integers representing the
# number of tokens used. You may reset them when starting a new
# ingestion or evaluation session.
embedding_tokens: int = 0
completion_tokens: int = 0


def add_embedding_tokens(n_tokens: int) -> None:
    """Add token count for embeddings.

    Parameters
    ----------
    n_tokens : int
        Number of tokens consumed by an embedding request.
    """
    global embedding_tokens
    embedding_tokens += max(0, int(n_tokens))


def add_completion_tokens(n_tokens: int) -> None:
    """Add token count for completions.

    Parameters
    ----------
    n_tokens : int
        Number of tokens consumed by a completion request.
    """
    global completion_tokens
    completion_tokens += max(0, int(n_tokens))


def _get_cost_per_1k(key: str) -> float:
    """Helper to retrieve cost per 1k tokens for a given key.

    Parameters
    ----------
    key : str
        Either ``embedding_per_1k_tokens`` or ``completion_per_1k_tokens``.

    Returns
    -------
    float
        Cost in USD per 1000 tokens. Defaults to 0.0 if not found.
    """
    try:
        return float(get_value(f"costs.{key}", 0.0))
    except Exception:
        return 0.0


def embedding_cost() -> float:
    """Compute the estimated cost of all embedding tokens consumed.

    Returns
    -------
    float
        Estimated cost in USD.
    """
    per_k = _get_cost_per_1k("embedding_per_1k_tokens")
    return (embedding_tokens / 1000.0) * per_k


def completion_cost() -> float:
    """Compute the estimated cost of all completion tokens consumed.

    Returns
    -------
    float
        Estimated cost in USD.
    """
    per_k = _get_cost_per_1k("completion_per_1k_tokens")
    return (completion_tokens / 1000.0) * per_k


def total_cost() -> float:
    """Return the sum of embedding and completion costs."""
    return embedding_cost() + completion_cost()


def reset() -> None:
    """Reset all token counters to zero."""
    global embedding_tokens, completion_tokens
    embedding_tokens = 0
    completion_tokens = 0


def get_cost_metrics() -> Dict[str, Any]:
    """Return a dictionary of current cost metrics.

    Returns
    -------
    dict
        Dictionary containing token counts and cost estimates.
    """
    return {
        "embedding_tokens": embedding_tokens,
        "completion_tokens": completion_tokens,
        "embedding_cost_usd": embedding_cost(),
        "completion_cost_usd": completion_cost(),
        "total_cost_usd": total_cost(),
    }


def log_costs() -> Dict[str, Any]:
    """Log the current cost metrics to MLflow if available.

    This function calls :func:`mlops.mlflow_logger.log_metrics` with the
    current cost metrics. If MLflow is not available or logging
    fails it silently ignores the error. The metrics dictionary is
    returned regardless of whether logging succeeds.

    Returns
    -------
    dict
        Dictionary of cost metrics as returned by
        :func:`get_cost_metrics`.
    """
    metrics = get_cost_metrics()
    if log_metrics is not None:
        try:
            log_metrics(metrics)  # type: ignore[arg-type]
        except Exception:
            pass
    return metrics