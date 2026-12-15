"""Retrieval-quality evaluation against a hand-written question set.

Metrics (computed at document level: did we retrieve the right *source*?):
- hit_rate@k   share of answerable questions with >=1 expected doc in the top k
- recall@k     share of expected docs found in the top k, averaged over questions
- mrr          mean reciprocal rank of the first expected doc (0 if not in top k)
- leakage      number of retrieved chunks the asking user was not allowed to see.
               Must be exactly 0: one leak is a security bug, not a quality dip.
- abstention_accuracy  share of questions where the retrieval gate made the right
               call (decline unanswerable ones, answer answerable ones)
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from emrag.models import Hit
from emrag.retrieve import PUBLIC, Retriever


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    question: str
    expected: tuple[str, ...]  # expected doc_ids; empty = should not be answerable
    groups: tuple[str, ...] = ()
    kind: str = "factual"

    @property
    def answerable(self) -> bool:
        return bool(self.expected)


@dataclass
class QuestionResult:
    id: str
    question: str
    kind: str
    expected: list[str]
    retrieved_docs: list[str]
    hit: bool
    recall: float
    reciprocal_rank: float
    leaked: int
    best_score: float
    abstained: bool
    abstention_correct: bool


@dataclass
class EvalReport:
    k: int
    mode: str
    metrics: dict[str, float]
    results: list[QuestionResult] = field(default_factory=list)


def load_questions(path: str | Path) -> tuple[list[EvalQuestion], dict[str, float]]:
    cfg = yaml.safe_load(Path(path).read_text())
    qs = [
        EvalQuestion(
            id=q["id"],
            question=q["question"],
            expected=tuple(q.get("expected") or ()),
            groups=tuple(q.get("groups") or ()),
            kind=q.get("kind", "factual"),
        )
        for q in cfg["questions"]
    ]
    ids = [q.id for q in qs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids")
    return qs, cfg.get("thresholds", {})


def dedupe_docs(hits: Sequence[Hit]) -> list[str]:
    seen: list[str] = []
    for h in hits:
        if h.chunk.doc_id not in seen:
            seen.append(h.chunk.doc_id)
    return seen


def score_question(q: EvalQuestion, hits: Sequence[Hit], min_score: float) -> QuestionResult:
    docs = dedupe_docs(hits)
    expected = set(q.expected)
    allowed = {PUBLIC, *q.groups}
    leaked = sum(1 for h in hits if not allowed & set(h.chunk.access))
    best = max((h.vector_score for h in hits), default=0.0)
    abstained = best < min_score
    rr = 0.0
    for rank, d in enumerate(docs, start=1):
        if d in expected:
            rr = 1.0 / rank
            break
    return QuestionResult(
        id=q.id,
        question=q.question,
        kind=q.kind,
        expected=sorted(expected),
        retrieved_docs=docs,
        hit=bool(expected & set(docs)),
        recall=len(expected & set(docs)) / len(expected) if expected else 0.0,
        reciprocal_rank=rr,
        leaked=leaked,
        best_score=round(best, 4),
        abstained=abstained,
        abstention_correct=abstained == (not q.answerable),
    )


def aggregate(
    results: Sequence[QuestionResult], questions: Sequence[EvalQuestion]
) -> dict[str, float]:
    answerable = [r for r, q in zip(results, questions, strict=True) if q.answerable]
    n = len(answerable) or 1
    return {
        "questions": float(len(results)),
        "answerable": float(len(answerable)),
        "hit_rate": round(sum(r.hit for r in answerable) / n, 4),
        "recall": round(sum(r.recall for r in answerable) / n, 4),
        "mrr": round(sum(r.reciprocal_rank for r in answerable) / n, 4),
        "leakage": float(sum(r.leaked for r in results)),
        "abstention_accuracy": round(
            sum(r.abstention_correct for r in results) / (len(results) or 1), 4
        ),
    }


def run_eval(
    retriever: Retriever,
    questions: Sequence[EvalQuestion],
    k: int,
    min_score: float,
    mode: str = "hybrid",
) -> EvalReport:
    results = []
    for q in questions:
        allowed = sorted({PUBLIC, *q.groups})
        vector = retriever.embedder.embed_query(q.question)
        if mode == "hybrid":
            hits = retriever.store.search(q.question, vector, k, allowed)
        else:
            hits = retriever.store.search(q.question, vector, k, allowed, mode=mode)
        results.append(score_question(q, hits, min_score))
    return EvalReport(k=k, mode=mode, metrics=aggregate(results, questions), results=results)


def check_thresholds(metrics: dict[str, float], thresholds: dict[str, float]) -> list[str]:
    failures = []
    for name, limit in thresholds.items():
        value = metrics[name.removeprefix("max_")]
        if name.startswith("max_"):
            if value > limit:
                failures.append(f"{name.removeprefix('max_')}={value} > {limit}")
        elif value < limit:
            failures.append(f"{name}={value} < {limit}")
    return failures


def render_markdown(
    main: EvalReport,
    ablations: Sequence[EvalReport],
    thresholds: dict[str, float],
    failures: list[str],
) -> str:
    m = main.metrics
    lines = [
        "# Retrieval evaluation",
        "",
        f"{int(m['questions'])} questions ({int(m['answerable'])} answerable), k = {main.k}, "
        f"mode = {main.mode}. Generated by `emrag eval`.",
        "",
        "| Metric | Value | Threshold |",
        "|---|---|---|",
    ]
    for name in ("hit_rate", "recall", "mrr", "abstention_accuracy", "leakage"):
        t = thresholds.get(name, thresholds.get(f"max_{name}"))
        op = "≤" if f"max_{name}" in thresholds else "≥"
        lines.append(f"| {name} | {m[name]} | {f'{op} {t}' if t is not None else '—'} |")
    lines += ["", f"**Gate: {'PASS' if not failures else 'FAIL: ' + '; '.join(failures)}**", ""]
    by_kind: dict[str, list[float]] = {}
    for r in main.results:
        group = "answerable" if r.expected else r.kind
        by_kind.setdefault(group, []).append(r.best_score)
    lines += [
        "## Similarity calibration (best cosine score per question)",
        "",
        "Used to choose `EMRAG_MIN_SCORE`, the retrieval gate below which the assistant declines.",
        "",
        "| Questions | n | min | max |",
        "|---|---|---|---|",
    ]
    for group, vals in sorted(by_kind.items()):
        lines.append(f"| {group} | {len(vals)} | {min(vals):.3f} | {max(vals):.3f} |")
    lines.append("")
    if ablations:
        lines += [
            "## Hybrid vs single-method retrieval",
            "",
            "| Mode | hit_rate | recall | mrr |",
            "|---|---|---|---|",
        ]
        for r in [main, *ablations]:
            m2 = r.metrics
            lines.append(f"| {r.mode} | {m2['hit_rate']} | {m2['recall']} | {m2['mrr']} |")
        lines.append("")
    misses = [
        r
        for r in main.results
        if (r.expected and not r.hit) or not r.abstention_correct or r.leaked
    ]
    lines += ["## Questions needing attention", ""]
    if not misses:
        lines.append("None.")
    for r in misses:
        issue = []
        if r.expected and not r.hit:
            issue.append("expected source not retrieved")
        if not r.abstention_correct:
            issue.append("declined wrongly" if r.abstained else "should have declined")
        if r.leaked:
            issue.append(f"LEAKED {r.leaked} chunk(s)")
        lines.append(
            f"- `{r.id}` {r.question} — {', '.join(issue)} "
            f"(best score {r.best_score}; got {', '.join(r.retrieved_docs[:3]) or 'nothing'})"
        )
    return "\n".join(lines) + "\n"


def write_json(path: str | Path, main: EvalReport, ablations: Sequence[EvalReport]) -> None:
    Path(path).write_text(
        json.dumps({"main": asdict(main), "ablations": [asdict(a) for a in ablations]}, indent=2)
        + "\n"
    )
