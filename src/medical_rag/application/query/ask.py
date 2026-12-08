"""Back-compat alias — prefer ``QueryPipeline``."""

from medical_rag.application.query.pipeline import QueryPipeline as AskQuestion

__all__ = ["AskQuestion"]
