"""Command line entry point: emrag fetch | ingest | ask | eval | stats | azure-schema."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from emrag.config import get_settings


def _settings_and_store():
    from emrag.stores.factory import get_store

    s = get_settings()
    return s, get_store(s)


def cmd_fetch(args) -> int:
    from emrag.fetch import fetch_snapshot
    from emrag.sources import load_sources

    s = get_settings()
    report = fetch_snapshot(load_sources(s.emrag_sources), s.emrag_snapshot_dir, delay_s=args.delay)
    print(report.summary())
    for name in ("gone", "removed_from_sources", "failed"):
        if ids := getattr(report, name):
            print(f"  {name}: {', '.join(ids)}")
    return 0


def cmd_ingest(args) -> int:
    from emrag.chunk import ChunkConfig
    from emrag.embed import get_embedder
    from emrag.sources import load_sources
    from emrag.sync import load_documents, sync

    s, store = _settings_and_store()
    docs = load_documents(load_sources(s.emrag_sources), s.emrag_snapshot_dir)
    embedder = get_embedder(s.emrag_embed_model, s.emrag_embed_cache_dir)
    cfg = ChunkConfig(max_words=s.emrag_chunk_words, overlap_words=s.emrag_chunk_overlap)
    report = sync(docs, store, embedder, cfg)
    print(f"[{s.emrag_store}] {report.summary()}")
    for name in ("new", "changed", "deleted"):
        if ids := getattr(report, name):
            print(f"  {name}: {', '.join(ids[:10])}{' ...' if len(ids) > 10 else ''}")
    store.close()
    return 0


def cmd_ask(args) -> int:
    from emrag.answer import answer_question
    from emrag.embed import get_embedder
    from emrag.llm import get_llm
    from emrag.retrieve import Retriever

    s, store = _settings_and_store()
    retriever = Retriever(store, get_embedder(s.emrag_embed_model, s.emrag_embed_cache_dir))
    ans = answer_question(
        args.question,
        retriever,
        get_llm(s),
        groups=args.groups,
        k=args.k or s.emrag_top_k,
        min_score=s.emrag_min_score,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "answer": ans.text,
                    "abstained": ans.abstained,
                    "reason": ans.reason,
                    "sources": [vars(x) for x in ans.sources],
                },
                indent=2,
            )
        )
    else:
        print(ans.render())
        if args.debug:
            print("\nRetrieved:")
            for h in ans.hits:
                print(f"  {h.vector_score:.3f} {h.score:.4f} {h.chunk.chunk_id} {h.chunk.access}")
    return 0


def cmd_eval(args) -> int:
    from emrag.embed import get_embedder
    from emrag.evaluation import (
        check_thresholds,
        load_questions,
        render_markdown,
        run_eval,
        write_json,
    )
    from emrag.retrieve import Retriever

    s, store = _settings_and_store()
    questions, thresholds = load_questions(args.questions)
    retriever = Retriever(store, get_embedder(s.emrag_embed_model, s.emrag_embed_cache_dir))
    k = args.k or s.emrag_top_k
    main = run_eval(retriever, questions, k, s.emrag_min_score)
    ablations = []
    if s.emrag_store == "duckdb" and not args.no_ablation:
        ablations = [
            run_eval(retriever, questions, k, s.emrag_min_score, mode=m)
            for m in ("vector", "keyword")
        ]
    failures = check_thresholds(main.metrics, thresholds)
    md = render_markdown(main, ablations, thresholds, failures)
    if args.out:
        Path(args.out).write_text(md)
        write_json(Path(args.out).with_suffix(".json"), main, ablations)
    print(md)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        _annotate(md)
    if failures and not args.no_gate:
        print("Retrieval quality gate FAILED", file=sys.stderr)
        return 1
    return 0


def _annotate(md: str) -> None:
    """Surface the report as GitHub Actions annotations (visible on the run page and via API)."""
    body = md.replace("%", "%25").replace("\r", "").replace("\n", "%0A")
    print(f"::notice title=Retrieval evaluation::{body}")


def cmd_stats(args) -> int:
    s, store = _settings_and_store()
    docs = store.indexed_docs()
    n_chunks = sum(len(d.chunk_ids) for d in docs.values())
    print(f"[{s.emrag_store}] documents={len(docs)} chunks={n_chunks}")
    return 0


def cmd_azure_schema(args) -> int:
    from emrag.stores.azure_search import index_definition

    s = get_settings()
    idx = index_definition(s.azure_search_index, args.dim)
    print(
        json.dumps(
            idx.serialize(keep_readonly=False) if hasattr(idx, "serialize") else idx.as_dict(),
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="emrag", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="refresh data/snapshot from the web sources")
    f.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    f.set_defaults(func=cmd_fetch)

    sub.add_parser("ingest", help="sync the index with the snapshot + local docs").set_defaults(
        func=cmd_ingest
    )

    a = sub.add_parser("ask", help="ask a question")
    a.add_argument("question")
    a.add_argument(
        "--as",
        dest="groups",
        action="append",
        default=[],
        metavar="GROUP",
        help="extra access group of the asking user, e.g. --as staff",
    )
    a.add_argument("--k", type=int)
    a.add_argument("--json", action="store_true")
    a.add_argument("--debug", action="store_true")
    a.set_defaults(func=cmd_ask)

    e = sub.add_parser("eval", help="run the retrieval evaluation and quality gate")
    e.add_argument("--questions", default="eval/questions.yaml")
    e.add_argument("--out", default="eval/results.md")
    e.add_argument("--k", type=int)
    e.add_argument("--no-gate", action="store_true", help="report only, never fail")
    e.add_argument("--no-ablation", action="store_true")
    e.set_defaults(func=cmd_eval)

    sub.add_parser("stats", help="show what the index holds").set_defaults(func=cmd_stats)

    z = sub.add_parser("azure-schema", help="print the Azure AI Search index definition")
    z.add_argument("--dim", type=int, default=384)
    z.set_defaults(func=cmd_azure_schema)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
