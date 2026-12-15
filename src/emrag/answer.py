"""Grounded answering: every claim cites a numbered source, or the assistant declines.

Two independent guards against answering without evidence:
1. Retrieval gate: if no chunk's cosine similarity reaches `min_score`, we do not
   call the LLM at all (cheaper, and immune to a model that "helpfully" guesses).
2. Model instruction: the prompt tells the model to reply INSUFFICIENT_CONTEXT
   when the sources don't contain the answer.
After generation, citations are validated: an answer citing no source, or only
sources that were not provided, is treated as a decline.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from emrag.llm import LLM, NO_ANSWER
from emrag.models import Hit
from emrag.retrieve import Retriever

SYSTEM_PROMPT = f"""You answer questions about the New Zealand electricity market using ONLY \
the numbered sources provided.

Rules:
- Every sentence must end with at least one citation like [1] or [2][3] that supports it.
- Use only facts stated in the sources. Do not use outside knowledge.
- If the sources do not contain the answer, reply with exactly: {NO_ANSWER}
- Be concise: at most 5 sentences."""

DECLINE_MESSAGE = (
    "I can't answer that from the indexed sources. Try rephrasing, or check the "
    "Electricity Authority website directly."
)
_CITATION = re.compile(r"\[(\d+)\]")


@dataclass
class Source:
    number: int
    title: str
    section: str
    url: str
    last_modified: str | None
    chunk_id: str


@dataclass
class Answer:
    question: str
    text: str
    abstained: bool
    reason: str = ""
    sources: list[Source] = field(default_factory=list)  # only the sources actually cited
    hits: list[Hit] = field(default_factory=list)

    def render(self) -> str:
        if self.abstained:
            return f"{self.text}\n\n(reason: {self.reason})"
        lines = [self.text, "", "Sources:"]
        for s in self.sources:
            where = f"{s.title} — {s.section}" if s.section else s.title
            date = f" (updated {s.last_modified})" if s.last_modified else ""
            lines.append(f"  [{s.number}] {where}{date}\n      {s.url}")
        return "\n".join(lines)


def build_prompt(question: str, hits: Sequence[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        c = h.chunk
        heading = f"{c.title} — {c.section}" if c.section else c.title
        blocks.append(f"[{i}] {heading} ({c.url})\n{c.text}")
    return "SOURCES:\n\n" + "\n\n".join(blocks) + f"\n\nQUESTION: {question}"


def answer_question(
    question: str,
    retriever: Retriever,
    llm: LLM,
    groups: Sequence[str] = (),
    k: int = 5,
    min_score: float = 0.62,
) -> Answer:
    hits = retriever.search(question, groups, k)
    if not hits or max(h.vector_score for h in hits) < min_score:
        best = max((h.vector_score for h in hits), default=0.0)
        return Answer(
            question, DECLINE_MESSAGE, True, f"best similarity {best:.2f} < {min_score}", hits=hits
        )

    raw = llm.complete(SYSTEM_PROMPT, build_prompt(question, hits)).strip()
    if NO_ANSWER in raw:
        return Answer(
            question, DECLINE_MESSAGE, True, "model found no answer in sources", hits=hits
        )

    cited = sorted({int(n) for n in _CITATION.findall(raw) if 1 <= int(n) <= len(hits)})
    if not cited:
        return Answer(question, DECLINE_MESSAGE, True, "answer had no valid citations", hits=hits)

    sources = [
        Source(
            number=n,
            title=hits[n - 1].chunk.title,
            section=hits[n - 1].chunk.section,
            url=hits[n - 1].chunk.url,
            last_modified=hits[n - 1].chunk.last_modified,
            chunk_id=hits[n - 1].chunk.chunk_id,
        )
        for n in cited
    ]
    return Answer(question, raw, False, sources=sources, hits=hits)
