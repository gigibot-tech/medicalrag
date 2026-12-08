"""UI factory + corpus path helpers (PrefSum-style presentation surface).

Composition: ``build_contracts()`` → ``create_ui(contracts)`` → FastAPI app.
"""

from __future__ import annotations

from pathlib import Path

from medical_rag.bootstrap import build_contracts
from medical_rag.contracts import MedicalRagContracts

__all__ = [
    "SourcePathError",
    "create_ui",
    "path_for_viewer",
    "safe_incoming_path",
    "serve_ui",
]


class SourcePathError(ValueError):
    """Raised when a requested source path is invalid or escapes incoming/."""


def path_for_viewer(incoming_dir: Path, path_str: str) -> str:
    """Return a path safe to put in /api/source (relative to incoming/ when possible)."""
    try:
        resolved = safe_incoming_path(incoming_dir, path_str)
        return resolved.relative_to(incoming_dir.resolve()).as_posix()
    except SourcePathError:
        return Path(path_str).name


def safe_incoming_path(incoming_dir: Path, path_str: str) -> Path:
    """Resolve a corpus path under incoming_dir.

    Accepts:
    - bare filename: ``cite_demo.pdf``
    - path under incoming: ``incoming/cite_demo.pdf``
    - cwd-relative repo path: ``data/incoming/cite_demo.pdf``
    - absolute path already inside incoming/
    """
    incoming = incoming_dir.resolve()
    raw = Path(path_str).expanduser()
    candidates: list[Path] = []

    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.append(incoming / raw)
        candidates.append(incoming / raw.name)
        candidates.append(Path.cwd() / raw)
        parts = raw.parts
        if "incoming" in parts:
            idx = parts.index("incoming")
            tail = Path(*parts[idx + 1 :]) if idx + 1 < len(parts) else Path()
            if str(tail):
                candidates.append(incoming / tail)

    for candidate in candidates:
        try:
            resolved = candidate.resolve()
            resolved.relative_to(incoming)
        except (ValueError, OSError):
            continue
        if resolved.is_file():
            return resolved

    raise SourcePathError("Source file not found")


def create_ui(contracts: MedicalRagContracts | None = None):
    """Build the FastAPI UI from DI contracts (or wire a fresh set)."""
    from medical_rag.presentation.web import create_app

    return create_app(contracts or build_contracts())


def serve_ui(
    contracts: MedicalRagContracts,
    *,
    host: str = "127.0.0.1",
    port: int = 8130,
) -> None:
    """Run uvicorn against an already-wired contracts container."""
    import uvicorn

    from medical_rag.presentation.web import create_app

    print(f"Medical RAG UI: http://{host}:{port}/ui")
    print(f"Health:         http://{host}:{port}/health")
    uvicorn.run(
        create_app(contracts),
        host=host,
        port=port,
        reload=False,
    )
