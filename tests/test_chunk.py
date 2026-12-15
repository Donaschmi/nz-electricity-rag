from emrag.chunk import ChunkConfig, chunk_document
from tests.conftest import make_doc


def _long_text(n_sentences: int) -> str:
    return " ".join(
        f"Sentence number {i} talks about trading period {i}." for i in range(n_sentences)
    )


def test_short_section_is_one_chunk_with_metadata():
    doc = make_doc("d1", {"Intro": "x " * 100})
    chunks = chunk_document(doc)
    assert len(chunks) == 1
    c = chunks[0]
    assert c.chunk_id == "d1__0000"
    assert c.section == "Intro"
    assert c.url.endswith("/d1")
    assert c.content_hash == doc.content_hash
    assert c.embed_text.startswith("D1 — Intro\n\n")


def test_long_section_windows_respect_size_and_overlap():
    cfg = ChunkConfig(max_words=60, overlap_words=15, min_words=10)
    doc = make_doc("d1", {"Body": _long_text(40)})
    chunks = chunk_document(doc, cfg)
    assert len(chunks) > 3
    assert all(len(c.text.split()) <= 60 for c in chunks)
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert a.text.split(". ")[-1] in b.text  # last sentence carried over
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_tiny_sections_are_merged_into_the_next():
    doc = make_doc("d1", {"A": "short one.", "A2": "short two.", "B": "y " * 100})
    chunks = chunk_document(doc)
    assert len(chunks) == 1  # A (2 words) + A2 (2 words) + B (100 words) fit in one chunk
    assert chunks[0].section == "A"
    assert "A2:" in chunks[0].text and "short two." in chunks[0].text


def test_never_spans_two_top_level_sections():
    cfg = ChunkConfig(max_words=500, overlap_words=0, min_words=10)
    doc = make_doc("d1", {"A": "alpha " * 50, "B": "beta " * 50})
    chunks = chunk_document(doc, cfg)
    assert [c.section for c in chunks] == ["A", "B"]


def test_chunking_is_deterministic():
    doc = make_doc("d1", {"Body": _long_text(80)})
    assert chunk_document(doc) == chunk_document(doc)
