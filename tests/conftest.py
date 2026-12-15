from __future__ import annotations

import pytest

from emrag.embed import HashingEmbedder
from emrag.extract import content_hash
from emrag.models import Document, Section
from emrag.stores.duckdb_store import DuckDBStore


def make_doc(doc_id: str, sections: dict[str, str], access=("public",), title=None) -> Document:
    secs = tuple(Section(heading_path=(h,) if h else (), text=t) for h, t in sections.items())
    title = title or doc_id.replace("_", " ").title()
    return Document(
        doc_id=doc_id,
        url=f"https://example.test/{doc_id}",
        title=title,
        sections=secs,
        access=tuple(access),
        content_hash=content_hash(title, tuple(access), secs),
    )


@pytest.fixture
def embedder():
    return HashingEmbedder()


@pytest.fixture
def store():
    s = DuckDBStore(":memory:")
    yield s
    s.close()
