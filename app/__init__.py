"""FastAPI backend package for Agentic Finance RAG.

This package exposes the API and core modules used by the FastAPI
application. It exists to make it possible to import ``app`` as a
package when running the backend. See ``app/main.py`` for the
application entrypoint.
"""

__all__ = ["api", "core", "main"]