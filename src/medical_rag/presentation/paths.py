"""Re-export shim — path helpers live in ``presentation.ui``."""

from medical_rag.presentation.ui import SourcePathError, path_for_viewer, safe_incoming_path

__all__ = ["SourcePathError", "path_for_viewer", "safe_incoming_path"]
