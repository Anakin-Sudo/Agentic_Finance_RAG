"""Simple summarisation helper for the RAG system.

For demonstration purposes this module implements a very naive
summarisation strategy when OpenAI is not available. If an API key
and the OpenAI package are configured the :mod:`utils.openai_manager`
is used to obtain a summary. Otherwise the input text is truncated.
"""

from __future__ import annotations

import logging

# Import from the top-level utils package. Avoid relative imports here.
from utils.openai_manager import summarise as _openai_summarise

logger = logging.getLogger(__name__)


class FinanceSummarizer:
    """Generate summaries using OpenAI GPT models with fallback."""

    def summarise(self, text: str, max_tokens: int = 150) -> str:
        """Return a concise summary of the supplied text.

        This method attempts to call OpenAI via the manager. If the call
        fails or the API is unavailable it returns the first
        ``max_tokens`` characters of the input instead.
        """
        try:
            summary = _openai_summarise(text, max_tokens=max_tokens)
            return summary
        except Exception as exc:
            logger.exception("Summarisation failed: %s", exc)
            return text[:max_tokens]