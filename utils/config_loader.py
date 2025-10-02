"""Configuration loader for Agentic Finance RAG.

This module centralises all configuration handling for the project.
Configuration values are read from a YAML file in the ``config``
directory, optionally overlaid by a ``secrets.json`` file and
environment variables. The order of precedence is:

1. Values defined in environment variables (prefixed by the upper‑case
   key name). For example, ``OPENAI_API_KEY`` overrides
   ``openai_api_key``.
2. Values defined in ``secrets.json`` inside the ``config`` folder.
3. Values defined in ``config.yaml`` inside the ``config`` folder.

To access configuration values use :func:`get_config` which returns a
singleton dictionary. The dictionary is deeply merged across sources
so that missing keys fall back to lower‑priority sources. Unknown
keys are ignored.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import yaml

DEFAULT_CONFIG: Dict[str, Any] = {
    # Default configuration values. These can be overridden in
    # ``config/config.yaml``, ``secrets.json`` or environment variables.
    "openai_api_key": None,
    "azure_blob_connection_string": None,
    "azure_blob_container": "finance-rag-index",
    "faiss_index_path": "/data/faiss.index",
    "embedding_dim": 1536,
    "vector_store_type": "faiss",
    # Retrieval parameters
    "retrieval": {
        "top_k": 5,
        "metric": "l2",
    },
    # Cost control settings for FinOps. You can set budgets or
    # thresholds here to control how often the agent makes API calls.
    "finops": {
        "max_embedding_cost_usd": None,
        "max_completion_cost_usd": None,
    },
    # Redis connection URL for caching query results. When running via
    # docker-compose this should point at the redis service.
    "redis_url": "redis://redis:6379/0",
    # Time to live (TTL) in seconds for cached query results. Set to
    # ``None`` to disable expiry.
    "query_cache_ttl": 86400,
    # Cost model specifying the price per 1 000 tokens for embeddings and
    # completions. These values are used solely for cost estimation and
    # can be updated as pricing changes.
    "costs": {
        "embedding_per_1k_tokens": 0.0001,
        "completion_per_1k_tokens": 0.002,
    },
    # MLflow tracking URI. The MLOps scripts will log metrics here.
    "mlflow_tracking_uri": "http://mlflow:5000",
}


def _read_yaml_config(config_dir: Path) -> Dict[str, Any]:
    """Read the YAML configuration file from the given directory.

    Parameters
    ----------
    config_dir : Path
        Directory containing ``config.yaml``.

    Returns
    -------
    dict
        Parsed YAML configuration or an empty dict if the file is
        missing.
    """
    config_path = config_dir / "config.yaml"
    if config_path.exists():
        with config_path.open() as f:
            return yaml.safe_load(f) or {}
    return {}


def _read_secrets(config_dir: Path) -> Dict[str, Any]:
    """Read secrets from ``secrets.json`` in the given directory.

    The secrets file should not be committed to version control. It
    contains sensitive values such as API keys. If the file does not
    exist an empty dictionary is returned.
    """
    secrets_path = config_dir / "secrets.json"
    if secrets_path.exists():
        with secrets_path.open() as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return {}
    return {}


def _merge_dicts(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge two dictionaries.

    Values from ``overlay`` take precedence over ``base``. If both values
    are dictionaries the merge happens recursively, otherwise the value
    from ``overlay`` overwrites the value in ``base``.
    """
    result: Dict[str, Any] = dict(base)
    for key, value in overlay.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _merge_dicts(result[key], value)
        else:
            result[key] = value
    return result


@lru_cache()
def get_config() -> Dict[str, Any]:
    """Load and cache the project configuration.

    The configuration is built from defaults, the YAML file, the
    secrets file and environment variables. See the module
    docstring for precedence rules.

    Returns
    -------
    dict
        The merged configuration dictionary.
    """
    # Determine the location of the config directory relative to this
    # file. We assume the structure ``PROJECT_ROOT/config``.
    config_dir = Path(__file__).resolve().parents[1] / "config"
    yaml_config = _read_yaml_config(config_dir)
    secrets_config = _read_secrets(config_dir)
    # Start with defaults and overlay YAML and secrets
    config = _merge_dicts(DEFAULT_CONFIG, yaml_config)
    config = _merge_dicts(config, secrets_config)
    # Overlay environment variables. Only consider keys present in
    # DEFAULT_CONFIG to avoid unbounded growth.
    env_overrides: Dict[str, Any] = {}
    for key in DEFAULT_CONFIG.keys():
        env_key = key.upper()
        if isinstance(DEFAULT_CONFIG[key], dict):
            # For nested dicts, check nested keys
            continue
        if env_key in os.environ and os.environ[env_key]:
            env_overrides[key] = os.environ[env_key]
    # Merge environment overrides on top
    config = _merge_dicts(config, env_overrides)
    return config


def get_value(key: str, default: Any = None) -> Any:
    """Helper to fetch a configuration value by key.

    Parameters
    ----------
    key : str
        Dot‑separated path to the configuration value (e.g.
        ``"retrieval.top_k"``).
    default : Any, optional
        Default value if the key is not found.

    Returns
    -------
    Any
        The configuration value or the supplied default.
    """
    parts = key.split(".")
    cfg = get_config()
    for part in parts:
        if isinstance(cfg, dict) and part in cfg:
            cfg = cfg[part]
        else:
            return default
    return cfg