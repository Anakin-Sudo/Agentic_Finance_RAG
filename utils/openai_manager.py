"""OpenAI API manager for embeddings and summarisation.

This module centralises calls to OpenAI's APIs. By routing all
embedding and chat completion requests through a single place we
enable unified error handling, cost tracking and future swapping of
the underlying provider. If the OpenAI package is not installed or
the API key is missing the functions gracefully fall back to dummy
implementations.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from .config_loader import get_value
from utils.cost_tracker import (
    add_embedding_tokens,
    add_completion_tokens,
    embedding_cost,
    completion_cost,
)

logger = logging.getLogger(__name__)

try:
    import openai  # type: ignore
except ImportError:  # pragma: no cover
    openai = None  # type: ignore


def get_embedding(text: str) -> np.ndarray:
    """Compute the embedding of a text using the configured model.

    The model name is currently fixed to ``text-embedding-3-small``.
    If the OpenAI package is unavailable or no API key is configured,
    a zero vector of ``embedding_dim`` length is returned.

    Parameters
    ----------
    text : str
        The text to embed.

    Returns
    -------
    numpy.ndarray
        A 1D float32 array representing the embedding.
    """
    dim = int(get_value("embedding_dim", 1536))
    api_key = get_value("openai_api_key")
    if openai is None or not api_key:
        logger.warning(
            "OpenAI embeddings not available or API key missing; returning zero vector.")
        return np.zeros((dim,), dtype=np.float32)
    try:
        resp = openai.Embedding.create(
            model="text-embedding-3-small",
            input=text,
            api_key=api_key,
        )
        # Extract token usage from the response. Some API versions
        # include a ``usage`` field with ``total_tokens``. If missing
        # we assume zero tokens were consumed.
        try:
            usage = resp.get("usage", {}) or {}
            total_tokens = int(usage.get("total_tokens", 0))
        except Exception:
            total_tokens = 0
        # Update cost tracker
        add_embedding_tokens(total_tokens)
        # Compute estimated cost for this call. We rely on the cost model
        # defined in configuration. Use a local import to avoid circular
        # dependency on utils.cost_tracker._get_cost_per_1k.
        from utils.cost_tracker import _get_cost_per_1k  # type: ignore
        per_k = _get_cost_per_1k("embedding_per_1k_tokens")
        this_cost = (total_tokens / 1000.0) * per_k
        # Check embedding budget; if exceeded return zero vector
        max_cost = get_value("finops.max_embedding_cost_usd")
        if max_cost is not None:
            try:
                max_c = float(max_cost)
            except Exception:
                max_c = None
            if max_c is not None:
                if (embedding_cost() + this_cost) > max_c:
                    logger.warning(
                        "Embedding cost budget exceeded; returning zero vector for this embedding"
                    )
                    return np.zeros((dim,), dtype=np.float32)
        return np.array(resp["data"][0]["embedding"], dtype=np.float32)
    except Exception as exc:
        logger.exception("OpenAI embedding failed: %s", exc)
        return np.zeros((dim,), dtype=np.float32)


def summarise(text: str, max_tokens: int = 150) -> str:
    """Summarise a long piece of text using OpenAI's chat API.

    If the OpenAI package is unavailable or the API key is missing,
    this function returns the first ``max_tokens`` characters of the
    input text. Errors are logged and result in a truncated output.

    Parameters
    ----------
    text : str
        The text to summarise.
    max_tokens : int
        The maximum number of tokens (approximate) for the summary.

    Returns
    -------
    str
        The summary text.
    """
    api_key = get_value("openai_api_key")
    if openai is None or not api_key:
        logger.warning("OpenAI API unavailable; returning truncated summary.")
        return text[:max_tokens]
    try:
        resp = openai.ChatCompletion.create(
            model="gpt-3.5-turbo-0125",
            messages=[
                {"role": "system", "content": "You are a helpful financial summariser."},
                {"role": "user", "content": f"Summarise the following text concisely:\n{text}"},
            ],
            max_tokens=max_tokens,
            temperature=0.5,
            api_key=api_key,
        )
        # Extract and record token usage
        try:
            usage = resp.get("usage", {}) or {}
            total_tokens = int(usage.get("total_tokens", 0))
        except Exception:
            total_tokens = 0
        add_completion_tokens(total_tokens)
        from utils.cost_tracker import _get_cost_per_1k  # type: ignore
        per_k = _get_cost_per_1k("completion_per_1k_tokens")
        this_cost = (total_tokens / 1000.0) * per_k
        # Budget enforcement
        max_cost = get_value("finops.max_completion_cost_usd")
        if max_cost is not None:
            try:
                max_c = float(max_cost)
            except Exception:
                max_c = None
            if max_c is not None and (completion_cost() + this_cost) > max_c:
                logger.warning(
                    "Completion cost budget exceeded; returning truncated summary instead of API result"
                )
                return text[:max_tokens]
        return resp["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        logger.exception("OpenAI summarisation failed: %s", exc)
        return text[:max_tokens]