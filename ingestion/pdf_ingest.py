"""
Utilities for ingesting PDF documents.

This module provides functionality to extract text from PDF files. It
leverages `pdfplumber` for native text extraction and falls back to
Tesseract OCR via `pytesseract` when text cannot be extracted (for
example on scanned documents). Each page of the PDF is returned as a
separate document with accompanying metadata.
"""

from __future__ import annotations

import logging
from typing import List, Dict, Any

try:
    import pdfplumber  # type: ignore
except ImportError:
    pdfplumber = None  # type: ignore

try:
    import pytesseract  # type: ignore
    from PIL import Image  # type: ignore
except ImportError:
    pytesseract = None  # type: ignore
    Image = None  # type: ignore

logger = logging.getLogger(__name__)


def ingest_pdf(file_path: str, company: str | None = None, year: str | None = None) -> List[Dict[str, Any]]:
    """Extract text from a PDF file and return documents with metadata.

    Parameters
    ----------
    file_path : str
        Path to the PDF file.
    company : str, optional
        Company name for metadata tagging.
    year : str, optional
        Year of the report for metadata tagging.

    Returns
    -------
    list of dict
        A list of document dictionaries with keys ``text`` and
        ``metadata``.
    """
    docs: List[Dict[str, Any]] = []
    if pdfplumber is None:
        logger.error("pdfplumber is not installed; cannot ingest PDFs.")
        return docs
    try:
        with pdfplumber.open(file_path) as pdf:
            for page_number, page in enumerate(pdf.pages, start=1):
                text = page.extract_text()
                if not text or not text.strip():
                    # Use OCR for scanned pages
                    if pytesseract and Image:
                        try:
                            page_image = page.to_image(resolution=300).original
                            text = pytesseract.image_to_string(page_image)
                        except Exception as ocr_exc:
                            logger.exception("OCR failed on page %s: %s", page_number, ocr_exc)
                            text = ""
                    else:
                        text = ""
                metadata = {
                    "page": page_number,
                    "company": company,
                    "year": year,
                    "source": file_path,
                }
                docs.append({"text": text, "metadata": metadata})
    except Exception as exc:
        logger.exception("Failed to read PDF %s: %s", file_path, exc)
    return docs