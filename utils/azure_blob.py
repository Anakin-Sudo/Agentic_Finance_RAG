"""Azure Blob Storage helper functions.

This module wraps common operations for uploading and downloading
files to Azure Blob Storage. These helpers read the connection
string and container name from the configuration via the
``config_loader``. The functions are designed to be safe even when
the Azure SDK is not installed by catching ImportErrors and
returning without throwing.

Example usage::

    from utils.config_loader import get_value
    from utils.azure_blob import upload_file, download_file

    # Upload a local file to Azure
    upload_file("/tmp/index.faiss", "faiss.index")

    # Download a file from Azure
    download_file("faiss.index", "/tmp/index.faiss")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from .config_loader import get_value

logger = logging.getLogger(__name__)

try:
    # azure-storage-blob is an optional dependency
    from azure.storage.blob import BlobServiceClient  # type: ignore
except ImportError:  # pragma: no cover
    BlobServiceClient = None  # type: ignore


def _get_blob_service_client() -> Optional["BlobServiceClient"]:
    """Initialise and return a BlobServiceClient.

    If the Azure SDK is not installed or the connection string is
    missing this function returns ``None`` and logs a warning.
    """
    connection_string: Optional[str] = get_value("azure_blob_connection_string")
    if BlobServiceClient is None:
        logger.warning("azure-storage-blob is not installed; skipping blob operations.")
        return None
    if not connection_string:
        logger.warning("Azure blob connection string is not configured; cannot perform blob operations.")
        return None
    try:
        return BlobServiceClient.from_connection_string(connection_string)
    except Exception as exc:
        logger.exception("Failed to create BlobServiceClient: %s", exc)
        return None


def upload_file(local_path: str, blob_name: str, overwrite: bool = True) -> bool:
    """Upload a local file to Azure Blob Storage.

    Parameters
    ----------
    local_path : str
        Path to the local file to upload.
    blob_name : str
        Name of the blob inside the configured container.
    overwrite : bool
        Whether to overwrite an existing blob with the same name.

    Returns
    -------
    bool
        ``True`` on success, ``False`` otherwise.
    """
    client = _get_blob_service_client()
    if client is None:
        return False
    container_name: str = get_value("azure_blob_container", "finance-rag-index")
    container = client.get_container_client(container_name)
    try:
        # Ensure the container exists; create if not
        container.create_container()
    except Exception:
        # The container likely already exists; ignore
        pass
    try:
        with open(local_path, "rb") as data:
            container.upload_blob(name=blob_name, data=data, overwrite=overwrite)
        logger.info("Uploaded %s to Azure Blob container %s as %s", local_path, container_name, blob_name)
        return True
    except Exception as exc:
        logger.exception("Failed to upload %s to Azure Blob: %s", local_path, exc)
        return False


def download_file(blob_name: str, local_path: str, overwrite: bool = True) -> bool:
    """Download a blob from Azure Blob Storage to a local file.

    Parameters
    ----------
    blob_name : str
        Name of the blob to download.
    local_path : str
        Path where the downloaded file will be written.
    overwrite : bool
        Whether to overwrite the local file if it exists.

    Returns
    -------
    bool
        ``True`` on success, ``False`` otherwise.
    """
    client = _get_blob_service_client()
    if client is None:
        return False
    container_name: str = get_value("azure_blob_container", "finance-rag-index")
    container = client.get_container_client(container_name)
    try:
        blob_client = container.get_blob_client(blob_name)
        data = blob_client.download_blob()
        mode = "wb" if overwrite or not Path(local_path).exists() else "xb"
        with open(local_path, mode) as f:
            f.write(data.readall())
        logger.info("Downloaded blob %s from container %s to %s", blob_name, container_name, local_path)
        return True
    except Exception as exc:
        logger.exception("Failed to download blob %s: %s", blob_name, exc)
        return False