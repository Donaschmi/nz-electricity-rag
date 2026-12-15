"""Heading-aware chunking.

1. Respect document structure: a chunk never spans two sections, so every chunk
   has a meaningful `section` for citations.
2. Small neighbouring sections under the same parent heading are merged, so we
   don't index lots of 15-word fragments with weak embeddings.
3. Long sections are cut into overlapping windows on sentence boundaries where
   possible, so a fact near a boundary is still retrievable from at least one chunk.

Sizes are in words: no tokenizer dependency, and ~220 words is ~300 tokens,
comfortably below bge-small's 512-token limit even with the title header.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from emrag.models import Chunk, Document, Section

_SENTENCE_END = re.compile(r"(?<=[.!?:;])\s+|\n+")


@dataclass(frozen=True)
class ChunkConfig:
    max_words: int = 220
    overlap_words: int = 40
    min_words: int = 40  # sections smaller than this are merged with neighbours


def _units(text: str) -> list[str]:
    """Split text into sentence-ish units (keeps list items and paragraphs intact)."""
    return [u.strip() for u in _SENTENCE_END.split(text) if u and u.strip()]


def _windows(text: str, cfg: ChunkConfig) -> list[str]:
    words = text.split()
    if len(words) <= cfg.max_words:
        return [text]
    out: list[str] = []
    current: list[str] = []
    count = 0
    for unit in _units(text):
        n = len(unit.split())
        if n > cfg.max_words:  # one giant "sentence" (e.g. a table): hard split by words
            if current:
                out.append(" ".join(current))
                current, count = [], 0
            uw = unit.split()
            step = cfg.max_words - cfg.overlap_words
            for i in range(0, len(uw), step):
                out.append(" ".join(uw[i : i + cfg.max_words]))
                if i + cfg.max_words >= len(uw):
                    break
            continue
        if count + n > cfg.max_words and current:
            out.append(" ".join(current))
            # carry the tail of the previous window forward as overlap
            tail: list[str] = []
            tail_count = 0
            for prev in reversed(current):
                pn = len(prev.split())
                if tail_count + pn > cfg.overlap_words:
                    break
                tail.insert(0, prev)
                tail_count += pn
            current, count = tail, tail_count
        current.append(unit)
        count += n
    if current:
        out.append(" ".join(current))
    return out


def _merge_small(sections: tuple[Section, ...], cfg: ChunkConfig) -> list[Section]:
    merged: list[Section] = []
    for sec in sections:
        if merged:
            prev = merged[-1]
            same_parent = prev.heading_path[:1] == sec.heading_path[:1]
            prev_words = len(prev.text.split())
            if (
                same_parent
                and prev_words < cfg.min_words
                and prev_words + len(sec.text.split()) <= cfg.max_words
            ):
                heading = prev.heading_path if prev.heading_path else sec.heading_path
                text = prev.text
                if sec.heading_path and sec.heading_path != prev.heading_path:
                    text += f"\n{sec.heading_path[-1]}:"
                merged[-1] = Section(heading_path=heading, text=f"{text}\n{sec.text}")
                continue
        merged.append(sec)
    return merged


def chunk_document(doc: Document, cfg: ChunkConfig | None = None) -> list[Chunk]:
    cfg = cfg or ChunkConfig()
    chunks: list[Chunk] = []
    for sec in _merge_small(doc.sections, cfg):
        for piece in _windows(sec.text, cfg):
            ordinal = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}__{ordinal:04d}",
                    doc_id=doc.doc_id,
                    ordinal=ordinal,
                    text=piece,
                    title=doc.title,
                    section=sec.heading,
                    url=doc.url,
                    access=doc.access,
                    content_hash=doc.content_hash,
                    last_modified=doc.last_modified,
                )
            )
    return chunks
