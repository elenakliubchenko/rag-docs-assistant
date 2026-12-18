"""Command line: index, search, ask, eval, serve."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import PROJECT_ROOT, ROLES, Settings


def _kb(settings: Settings):
    from .indexing import build

    kb = build(settings)
    for error in kb.errors:
        print(f"skipped {error}", file=sys.stderr)
    return kb


def _assistant(settings: Settings, kb):
    import anthropic

    from .assistant import Assistant

    return Assistant(anthropic.Anthropic(), kb.searcher, settings.claude_model, settings.claude_effort)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docs-assistant", description="Handbook assistant over a folder of documents.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("index", help="index the docs folder (only changed files are re-embedded)")
    p_search = sub.add_parser("search", help="show what retrieval finds, no API calls")
    p_search.add_argument("query")
    p_search.add_argument("--role", default="employee", choices=sorted(ROLES))
    p_search.add_argument("--mode", default="hybrid", choices=["hybrid", "bm25", "dense"])
    p_search.add_argument("-k", type=int, default=5)
    p_ask = sub.add_parser("ask", help="ask one question (calls the Claude API)")
    p_ask.add_argument("question")
    p_ask.add_argument("--role", default="employee", choices=sorted(ROLES))
    p_eval = sub.add_parser("eval", help="retrieval quality on the evals/*.jsonl case files, no API calls")
    p_eval.add_argument("--cases", nargs="+", default=sorted(str(p) for p in (PROJECT_ROOT / "evals").glob("*.jsonl")))
    p_eval.add_argument("-k", type=int, default=5)
    p_serve = sub.add_parser("serve", help="run the web demo")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()

    if args.command == "index":
        kb = _kb(settings)
        print(f"{kb.report.summary()}. {len(kb.documents)} documents, {len(kb.searcher.chunks)} chunks.")
        return 0

    if args.command == "search":
        kb = _kb(settings)
        hits = kb.searcher.search(args.query, args.role, k=args.k, mode=args.mode)
        if not hits:
            print("Nothing relevant found.")
        for i, hit in enumerate(hits, 1):
            print(f"{i}. {hit.chunk.heading}  [{hit.chunk.doc_id}]  similarity={hit.dense:.3f} bm25={hit.bm25:.2f}")
            print("   " + hit.chunk.text[:200].replace("\n", " ") + ("..." if len(hit.chunk.text) > 200 else ""))
        return 0

    if args.command == "eval":
        from .evaluate import evaluate, format_table, load_cases

        kb = _kb(settings)
        print(f"k={args.k}, embedder {kb.searcher.embedder.name}, default mode {kb.searcher.default_mode}")
        for path in args.cases:
            cases = load_cases(Path(path))
            results = [evaluate(kb.searcher, cases, mode, k=args.k) for mode in ("bm25", "dense", "hybrid")]
            print(f"\n{Path(path).name}: {len(cases)} cases\n")
            print(format_table([r.row() for r in results]))
            for r in results:
                for q in r.misses:
                    print(f"  {r.mode} missed: {q}")
        return 0

    if args.command == "ask":
        from .assistant import Session

        kb = _kb(settings)
        answer = _assistant(settings, kb).ask(Session(role=args.role), args.question)
        for part in answer.parts:
            print(part.text + "".join(f"[{n}]" for n in part.sources), end="")
        print()
        for source in answer.sources:
            print(f"[{source.number}] {source.title} › {source.section} ({source.doc_id})")
        print(f"searches: {answer.searches}  status: {answer.status}")
        return 0

    if args.command == "serve":
        import uvicorn

        from .app import create_app

        kb = _kb(settings)
        print(f"{kb.report.summary()}. Open http://{args.host}:{args.port}")
        uvicorn.run(create_app(kb, lambda: _assistant(settings, kb)), host=args.host, port=args.port)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
