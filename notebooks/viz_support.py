"""Small helpers for the LlamaIndex vs OpenRAG-blocks notebook.

Mirrors the uqlab `notebook_support` pattern: load eval JSON, normalize rows,
plot backend metrics without depending on a live Ollama/Chroma session.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

METRIC_COLS = ("hit_at_5", "answerability_accuracy", "support_rate")
METRIC_LABELS = {
    "hit_at_5": "hit@5",
    "answerability_accuracy": "answerability",
    "support_rate": "support",
}
BACKEND_COLORS = {
    "llamaindex": "#2A6F97",
    "openrag_blocks": "#E76F51",
    "hybrid": "#2A9D8F",
}


def find_project_root(start: Path | None = None) -> Path:
    """Walk up until medical-rag root (has pyproject + data/eval)."""
    here = (start or Path.cwd()).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "pyproject.toml").exists() and (candidate / "data" / "eval").exists():
            return candidate
        # notebook may live under notebooks/
        if candidate.name == "notebooks" and (candidate.parent / "data" / "eval").exists():
            return candidate.parent
    raise FileNotFoundError("Could not locate medical-rag project root from cwd")


def eval_dir(root: Path | None = None) -> Path:
    return (root or find_project_root()) / "data" / "eval"


def load_baseline(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_backend_compare(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "backends" in data:
        return list(data["backends"])
    raise ValueError(f"Unexpected backend_compare shape in {path}")


def scores_frame_from_baselines(eval_root: Path) -> pd.DataFrame:
    """Prefer per-backend baseline_*.json (may differ in holdout size)."""
    rows: list[dict[str, Any]] = []
    for path in sorted(eval_root.glob("baseline_*.json")):
        payload = load_baseline(path)
        scores = payload.get("scores", payload)
        if not isinstance(scores, dict) or "backend" not in scores:
            continue
        rows.append(dict(scores))
    if not rows:
        raise FileNotFoundError(f"No baseline_*.json under {eval_root}")
    return pd.DataFrame(rows).sort_values("backend").reset_index(drop=True)


def scores_frame_from_compare(eval_root: Path) -> pd.DataFrame:
    rows = load_backend_compare(eval_root / "backend_compare.json")
    return pd.DataFrame(rows).sort_values("backend").reset_index(drop=True)


def protocol_label(row: pd.Series) -> str:
    return (
        f"ingest={int(row['ingest_limit'])} · "
        f"in={int(row['n_in_corpus'])}+out={int(row['n_out_corpus'])}"
    )


def plot_metric_bars(df: pd.DataFrame, *, title: str = "Backend metrics") -> plt.Figure:
    """Grouped bars for hit@5 / answerability / support (+ chunk counts twin)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})

    plot_df = df.copy()
    plot_df["label"] = plot_df.apply(
        lambda r: f"{r['backend']}\n({protocol_label(r)})", axis=1
    )
    x = range(len(plot_df))
    width = 0.25
    ax = axes[0]
    for i, col in enumerate(METRIC_COLS):
        offsets = [xi + (i - 1) * width for xi in x]
        colors = [BACKEND_COLORS.get(b, "#555") for b in plot_df["backend"]]
        # keep backend hue; darken slightly per metric via alpha
        bars = ax.bar(
            offsets,
            plot_df[col].astype(float),
            width=width,
            label=METRIC_LABELS[col],
            color=colors,
            alpha=0.55 + 0.2 * i,
            edgecolor="white",
        )
        for bar, val in zip(bars, plot_df[col].astype(float)):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.0%}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xticks(list(x))
    ax.set_xticklabels(plot_df["label"], fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    ax.axhline(1.0, color="#bbb", lw=0.8, ls="--")

    ax2 = axes[1]
    chunk_colors = [BACKEND_COLORS.get(b, "#555") for b in plot_df["backend"]]
    ax2.bar(plot_df["backend"], plot_df["indexed_chunks"].astype(int), color=chunk_colors)
    ax2.set_title("Indexed chunks")
    ax2.set_ylabel("count")
    for i, (backend, n) in enumerate(zip(plot_df["backend"], plot_df["indexed_chunks"])):
        ax2.text(i, int(n) + max(2, int(n) * 0.02), str(int(n)), ha="center", fontsize=9)
    ax2.tick_params(axis="x", rotation=15)

    fig.tight_layout()
    return fig


def describe_eval_coverage(df: pd.DataFrame) -> str:
    """Human note when backends were not evaluated on the same holdout size."""
    protocols = {
        (int(r.ingest_limit), int(r.n_in_corpus), int(r.n_out_corpus))
        for r in df.itertuples()
    }
    if len(protocols) == 1:
        lim, nin, nout = next(iter(protocols))
        return f"All backends share protocol ingest={lim}, {nin}+{nout}."
    lines = ["Holdout sizes differ across baseline_*.json — compare rates carefully:"]
    for r in df.itertuples():
        lines.append(
            f"- {r.backend}: ingest={int(r.ingest_limit)}, "
            f"{int(r.n_in_corpus)}+{int(r.n_out_corpus)}, "
            f"support_n={int(r.support_n)}"
        )
    return "\n".join(lines)
