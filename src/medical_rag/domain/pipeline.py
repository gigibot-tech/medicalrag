"""Re-export shim — pipeline types live in ``domain.ports``."""

from medical_rag.domain.ports import PipelineBackend, PipelinePorts

__all__ = ["PipelineBackend", "PipelinePorts"]
