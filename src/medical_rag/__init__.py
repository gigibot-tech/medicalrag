"""Local medical RAG — modular, trigger-driven ingest (UQLab-style jobs + DI)."""

__version__ = "0.1.0"

from medical_rag.bootstrap import build_app, build_contracts, build_handler
from medical_rag.contracts import MedicalRagContracts
from medical_rag.jobs import JobHandler

__all__ = [
    "MedicalRagContracts",
    "JobHandler",
    "build_app",
    "build_contracts",
    "build_handler",
    "__version__",
]
