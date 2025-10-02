"""End‑to‑end ingestion pipeline for the RAG system.

This script provides a command‑line interface to ingest PDF documents
and update the vector index. It performs the following steps:

1. Extract text and metadata from each PDF page using
   ``pdf_ingest.ingest_pdf``.
2. Split documents into overlapping chunks via
   ``preprocess.chunk_documents``.
3. Compute embeddings for each chunk and add them to the configured
   vector store using ``index_builder.index_chunks``.
4. Persist the index locally and optionally upload it to Azure Blob
   Storage.

Example usage::

    python -m ingestion.pipeline --pdf /path/to/report.pdf --company ACME --year 2024

You can also specify a directory with ``--input-dir`` to ingest all
PDFs in that directory.
"""

import argparse
import logging
from pathlib import Path

from utils.config_loader import get_value
from utils.azure_blob import upload_file
# Import submodules explicitly rather than relying on the ingestion
# package namespace. This avoids import errors when ``ingestion``
# defines ``__all__`` but does not import submodules.
from ingestion.pdf_ingest import ingest_pdf
from ingestion.preprocess import chunk_documents
from ingestion.index_builder import index_chunks

logger = logging.getLogger(__name__)


def ingest_file(file_path, company=None, year=None):
    """Ingest a single PDF file into the vector index."""
    docs = ingest_pdf(file_path, company=company, year=year)
    chunks = chunk_documents(docs)
    added = index_chunks(chunks)
    return added


def ingest_directory(input_dir, company=None, year=None):
    """Ingest all PDF files from a directory."""
    total_added = 0
    path = Path(input_dir)
    for file in path.glob("*.pdf"):
        comp = company or file.stem
        added = ingest_file(str(file), company=comp, year=year)
        total_added += added
        logger.info("Indexed %s chunks from %s", added, file)
    return total_added


def upload_index_to_blob():
    """Upload the local vector index files to Azure Blob Storage."""
    index_path = Path(get_value("faiss_index_path", "/data/faiss.index"))
    blob_name = index_path.name
    meta_blob_name = f"{blob_name}.meta"
    upload_file(str(index_path), blob_name)
    upload_file(str(index_path) + ".meta", meta_blob_name)


def main(args=None):
    parser = argparse.ArgumentParser(description="Ingest PDF reports and update the vector index.")
    parser.add_argument("--pdf", dest="pdf", help="Path to a PDF file to ingest.")
    parser.add_argument("--input-dir", dest="input_dir", help="Directory of PDF files to ingest.")
    parser.add_argument("--company", dest="company", help="Company name for metadata tagging.")
    parser.add_argument("--year", dest="year", help="Year of the report for metadata tagging.")
    parser.add_argument("--upload", action="store_true", help="Upload the updated index to Azure Blob after ingestion.")
    parsed = parser.parse_args(args)
    if parsed.pdf:
        added = ingest_file(parsed.pdf, company=parsed.company, year=parsed.year)
        logger.info("Added %s chunks from %s", added, parsed.pdf)
    if parsed.input_dir:
        total = ingest_directory(parsed.input_dir, company=parsed.company, year=parsed.year)
        logger.info("Added %s chunks from directory %s", total, parsed.input_dir)
    if parsed.upload:
        upload_index_to_blob()
        logger.info("Uploaded index to Azure Blob.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
