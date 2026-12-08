"""Re-export shim — holdout dataset helpers live in ``eval.scoring``."""

from medical_rag.application.eval.scoring import EvalExample, HoldoutSet, sample_holdout

__all__ = ["EvalExample", "HoldoutSet", "sample_holdout"]
