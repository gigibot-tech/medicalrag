#!/usr/bin/env python3
"""One-go pipeline: sample PDF → Docling ingest → ask → citation UI.

Usage (from medical-rag root):

    uv sync --extra openrag-blocks --extra ui
    uv run python scripts/one_go_pdf_ui.py
    # same as: uv run medical-rag demo --backend hybrid
"""

from __future__ import annotations

import sys

from medical_rag.presentation.cli import main


if __name__ == "__main__":
    argv = ["demo", *sys.argv[1:]]
    raise SystemExit(main(argv))
