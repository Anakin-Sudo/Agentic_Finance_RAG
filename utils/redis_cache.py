"""Redis-based caching utilities for query results.

This module provides functions to cache and retrieve query results
using Redis. Caching reduces repeated calls to expensive embedding
and language model APIs by storing the final answer for a given
question. The Redis connection URL and TTL are read from the
configuration. If Redis is not available the cache functions
silently fall back to an in-memory dictionary.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from utils.config_loader import get_value

logger = logging.getLogger(__name__)

try:
    import redis  # type: ignore
except ImportError:  # pragma: no cover
    redis = None  # type: ignore

# In-memory fallback cache when Redis is unavailable. Only used when
# ``redis`` module cannot be imported or the connection fails. Note
# that this is not shared across processes or containers.
_local_cache: dict[str, Any] = {}

# Singleton Redis client. Lazily initialised on first use.
_client: Optional[Any] = None


def _get_client() -> Optional[Any]:
    """Return a Redis client or ``None`` if not available.

    The connection URL is read from the configuration under
    ``redis_url``. This function initialises the client the first
    time it is called and caches the instance for subsequent calls.

    Returns
    -------
    redis.Redis or None
        A Redis client instance or ``None`` if Redis is not installed
        or the connection could not be established.
    """
    global _client
    if _client is not None:
        return _client
    if redis is None:
        logger.warning("redis package not installed; using in-memory cache")
        return None
    url = get_value("redis_url")
    if not url:
        logger.warning("Redis URL not configured; caching disabled")
        return None
    try:
        _client = redis.from_url(url)  # type: ignore[attr-defined]
        # Test connection
        _client.ping()
        return _client
    except Exception as exc:
        logger.warning("Failed to connect to Redis at %s: %s", url, exc)
        _client = None
        return None


def get_cached_query(query: str) -> Optional[dict]:
    """Retrieve a cached response for the given query.

    Parameters
    ----------
    query : str
        The natural language question to look up.

    Returns
    -------
    dict or None
        The cached result if found, otherwise ``None``.
    """
    client = _get_client()
    key = query.strip().lower()
    if client is not None:
        try:
            value = client.get(key)
            if value is not None:
                return json.loads(value.decode("utf-8"))
        except Exception as exc:
            logger.warning("Error fetching from Redis cache: %s", exc)
            return None
    # Fallback to local cache
    return _local_cache.get(key)


def set_cached_query(query: str, result: dict) -> None:
    """Cache the response for a query.

    The entry will expire after the configured TTL if Redis is used.

    Parameters
    ----------
    query : str
        The natural language question.
    result : dict
        The response to cache. Must be JSON serialisable.
    """
    client = _get_client()
    key = query.strip().lower()
    ttl = get_value("query_cache_ttl")
    try:
        data = json.dumps(result)
    except Exception as exc:
        logger.warning("Failed to serialise cache value for query '%s': %s", query, exc)
        return
    if client is not None:
        try:
            if ttl is not None:
                client.setex(key, int(ttl), data)
            else:
                client.set(key, data)
        except Exception as exc:
            logger.warning("Error setting Redis cache: %s", exc)
    else:
        _local_cache[key] = result