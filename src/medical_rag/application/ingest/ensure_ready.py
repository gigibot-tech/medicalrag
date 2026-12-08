"""Re-export shim — ``EnsureIndexReady`` lives in ``ingest.pipeline``."""

from medical_rag.application.ingest.pipeline import EnsureIndexReady

__all__ = ["EnsureIndexReady"]
