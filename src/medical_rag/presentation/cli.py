"""CLI — thin argparse shell over JobHandler (PrefSum composition-root style)."""

from __future__ import annotations

import argparse
import os

from medical_rag.bootstrap import build_contracts, build_handler
from medical_rag.domain.pipeline import PipelineBackend

_BACKENDS = [b.value for b in PipelineBackend]


def _backend_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        choices=_BACKENDS,
        default=None,
        help="Pipeline backend: llamaindex | openrag_blocks | hybrid",
    )


def cmd_ingest(args: argparse.Namespace) -> int:
    return build_handler(backend=args.backend).ingest(
        source_ids=args.sources,
        limit=args.limit,
        rebuild=args.rebuild,
    ).code


def cmd_ask(args: argparse.Namespace) -> int:
    return build_handler(backend=args.backend).ask(
        args.question, limit=args.limit
    ).code


def cmd_chat(args: argparse.Namespace) -> int:
    return build_handler(backend=args.backend).chat(limit=args.limit).code


def cmd_ui(args: argparse.Namespace) -> int:
    if args.backend:
        os.environ["PIPELINE_BACKEND"] = args.backend
    return build_handler(backend=args.backend).ui(
        host=args.host, port=args.port
    ).code


def cmd_demo(args: argparse.Namespace) -> int:
    backend = args.backend or "hybrid"
    os.environ["PIPELINE_BACKEND"] = backend
    return build_handler(backend=backend).demo(
        question=args.question,
        host=args.host,
        port=args.port,
    ).code


def cmd_eval(args: argparse.Namespace) -> int:
    backends = args.backends or ([args.backend] if args.backend else ["llamaindex"])
    primary = backends[0]
    handler = build_handler(backend=primary)
    return handler.eval(
        backends=backends,
        ingest_limit=args.ingest_limit,
        fetch_limit=args.fetch_limit,
        n_in=args.in_corpus,
        n_out=args.out_corpus,
        support_n=args.support_n,
        seed=args.seed,
        rebuild=args.rebuild,
        write_feature=args.write_feature,
        build_contracts_fn=build_contracts,
    ).code


def cmd_watch(args: argparse.Namespace) -> int:
    return build_handler(backend=args.backend).watch(
        limit=args.limit, interval=args.interval
    ).code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="medical-rag", description="Local medical RAG")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Manually trigger ingest")
    ingest.add_argument("--limit", type=int, default=None, help="Max MedQuAD rows")
    ingest.add_argument("--rebuild", action="store_true", help="Drop and rebuild index")
    ingest.add_argument(
        "--sources",
        nargs="+",
        default=["medquad", "incoming"],
        choices=["medquad", "incoming"],
    )
    _backend_arg(ingest)
    ingest.set_defaults(func=cmd_ingest)

    ask = sub.add_parser("ask", help="Ask one question")
    ask.add_argument("question", help="Medical question")
    ask.add_argument("--limit", type=int, default=None, help="MedQuAD limit if auto-ingest")
    _backend_arg(ask)
    ask.set_defaults(func=cmd_ask)

    chat = sub.add_parser("chat", help="Interactive REPL")
    chat.add_argument("--limit", type=int, default=None, help="MedQuAD limit if auto-ingest")
    _backend_arg(chat)
    chat.set_defaults(func=cmd_chat)

    watch = sub.add_parser("watch", help="Watch incoming dir and keep index warm")
    watch.add_argument("--limit", type=int, default=None)
    watch.add_argument("--interval", type=float, default=2.0)
    _backend_arg(watch)
    watch.set_defaults(func=cmd_watch)

    ui = sub.add_parser("ui", help="Simple browser chat UI")
    ui.add_argument("--host", default="127.0.0.1")
    ui.add_argument("--port", type=int, default=8130)
    _backend_arg(ui)
    ui.set_defaults(func=cmd_ui)

    demo = sub.add_parser(
        "demo",
        help="One-shot PDF citation demo: ingest sample PDF → ask → UI",
    )
    demo.add_argument(
        "--question",
        default="What is coloboma?",
        help="Question to ask after ingest",
    )
    demo.add_argument("--host", default="127.0.0.1")
    demo.add_argument("--port", type=int, default=8130)
    demo.add_argument(
        "--backend",
        choices=_BACKENDS,
        default="hybrid",
        help="Docling provenance backends: hybrid (default) or openrag_blocks",
    )
    demo.set_defaults(func=cmd_demo)

    ev = sub.add_parser("eval", help="MedQuAD holdout baseline (hit@5, answerability, support)")
    ev.add_argument("--ingest-limit", type=int, default=80, help="MedQuAD rows to index")
    ev.add_argument("--fetch-limit", type=int, default=400, help="Rows to load for out-of-corpus sample")
    ev.add_argument("--in-corpus", type=int, default=20)
    ev.add_argument("--out-corpus", type=int, default=5)
    ev.add_argument("--support-n", type=int, default=10, help="Generated answers to judge")
    ev.add_argument("--seed", type=int, default=42)
    ev.add_argument("--rebuild", action="store_true")
    _backend_arg(ev)
    ev.add_argument(
        "--backends",
        nargs="+",
        choices=_BACKENDS,
        default=None,
        help="Compare multiple backends in one run",
    )
    ev.add_argument(
        "--write-feature",
        action="store_true",
        default=True,
        help="Write scores into features/local-medical-rag.md",
    )
    ev.add_argument("--no-write-feature", dest="write_feature", action="store_false")
    ev.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
