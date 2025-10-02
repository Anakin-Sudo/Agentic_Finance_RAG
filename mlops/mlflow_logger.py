"""
Wrapper around MLflow logging for the RAG project.

This module provides convenience functions to log parameters,
metrics and artifacts to an MLflow tracking server. The tracking
URI is read from the configuration. Use these functions in your
training and evaluation scripts to keep a record of experiments.
"""

import logging
from typing import Any, Dict

try:
    import mlflow  # type: ignore
except ImportError:
    mlflow = None  # type: ignore

# Use the central config loader instead of the old backend settings. The
# tracking URI is read from the configuration via ``utils.config_loader``.
from utils.config_loader import get_value

logger = logging.getLogger(__name__)


def _ensure_mlflow() -> None:
    if mlflow is None:
        raise RuntimeError("mlflow package not installed. Install mlflow to enable logging.")
    # Set the MLflow tracking URI from the configuration. This value may
    # come from config.yaml, secrets.json or environment variables.
    uri = get_value("mlflow_tracking_uri", None)
    if uri:
        mlflow.set_tracking_uri(uri)


def log_params(params: Dict[str, Any]) -> None:
    """Log a dictionary of parameters to MLflow."""
    _ensure_mlflow()
    for key, value in params.items():
        mlflow.log_param(key, value)


def log_metrics(metrics: Dict[str, float]) -> None:
    """Log a dictionary of metrics to MLflow."""
    _ensure_mlflow()
    for key, value in metrics.items():
        mlflow.log_metric(key, value)


def log_artifact(file_path: str, artifact_path: str | None = None) -> None:
    """Log an artifact (file or directory) to MLflow."""
    _ensure_mlflow()
    mlflow.log_artifact(file_path, artifact_path)