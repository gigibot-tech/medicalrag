"""Re-export shim — conversation log lives in ``query.pipeline``."""

from medical_rag.application.query.pipeline import conversations_dir, log_ask

__all__ = ["conversations_dir", "log_ask"]
