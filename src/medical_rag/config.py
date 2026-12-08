"""Re-export shim — settings live in ``context``."""

from medical_rag.context import Settings, get_settings

__all__ = ["Settings", "get_settings"]
