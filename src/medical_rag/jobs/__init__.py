"""Jobs package — PrefSum-style job facade for medical-rag."""

from medical_rag.jobs.handler import JOB_NAMES, JobHandler, JobResult, ensure_demo_pdf

__all__ = ["JOB_NAMES", "JobHandler", "JobResult", "ensure_demo_pdf"]
