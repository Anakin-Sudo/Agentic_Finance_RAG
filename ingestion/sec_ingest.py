"""
SEC Edgar ingestion utilities.

This script contains functions to download 10‑K/10‑Q filings from the
SEC Edgar system. The SEC provides a REST API for recent filings.
Because network access is disabled in many environments, these
functions are written defensively: they construct the URLs and
headers but do not make network calls if the ``requests`` library is
unavailable.
"""

import logging
from typing import List, Dict

try:
    import requests  # type: ignore
except ImportError:
    requests = None  # type: ignore

logger = logging.getLogger(__name__)


def fetch_filings(cik: str, form_type: str = "10-K", count: int = 5) -> List[Dict[str, str]]:
    """Fetch filing metadata from SEC EDGAR.

    Parameters
    ----------
    cik : str
        The Central Index Key of the company (can be 10 digits with
        leading zeros).
    form_type : str
        The type of filing to download (e.g. '10-K', '10-Q').
    count : int
        The maximum number of filings to return.

    Returns
    -------
    list of dict
        A list of metadata dictionaries for each filing. Each dict
        contains at least a ``url`` key pointing at the document.
    """
    if requests is None:
        logger.warning("requests package not available; cannot fetch SEC filings.")
        return []
    # Normalize CIK to 10 digits
    cik_padded = cik.zfill(10)
    # The SEC submissions endpoint returns JSON with the latest filings
    endpoint = f"https://data.sec.gov/submissions/CIK{cik_padded}.json"
    headers = {
        "User-Agent": "Agentic-Finance-RAG/0.1 (email@example.com)",
        "Accept-Encoding": "gzip, deflate",
        "Host": "data.sec.gov",
    }
    try:
        resp = requests.get(endpoint, headers=headers, timeout=30)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        logger.exception("Failed to fetch filings: %s", exc)
        return []
    results = []
    if not data:
        return results
    filings = data.get("filings", {}).get("recent", {})
    accession_numbers = filings.get("accessionNumber", [])
    forms = filings.get("form", [])
    urls = filings.get("primaryDocument", [])
    for form, acc_no, doc in zip(forms, accession_numbers, urls):
        if form != form_type:
            continue
        accession = acc_no.replace("-", "")
        file_url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession}/{doc}"
        results.append({"form": form, "url": file_url})
        if len(results) >= count:
            break
    return results