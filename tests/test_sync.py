from emrag.chunk import ChunkConfig
from emrag.sync import sync
from tests.conftest import make_doc

CFG = ChunkConfig(max_words=30, overlap_words=5, min_words=5)


def _v1():
    return [
        make_doc("spot", {"Prices": "Spot prices are set every half hour at grid nodes. " * 6}),
        make_doc("hedge", {"Hedges": "Hedge contracts manage spot price risk for retailers. " * 6}),
        make_doc("meters", {"Meters": "Smart meters record consumption every half hour. " * 6}),
    ]


def test_first_run_indexes_everything(store, embedder):
    r = sync(_v1(), store, embedder, CFG)
    assert sorted(r.new) == ["hedge", "meters", "spot"]
    assert r.chunks_upserted == store.count() > 3


def test_rerun_is_a_noop(store, embedder):
    sync(_v1(), store, embedder, CFG)
    before = store.indexed_docs()
    r = sync(_v1(), store, embedder, CFG)
    assert r.new == r.changed == r.deleted == []
    assert r.chunks_upserted == r.chunks_deleted == 0
    assert sorted(r.unchanged) == ["hedge", "meters", "spot"]
    assert store.indexed_docs() == before


def test_changed_added_and_deleted_documents(store, embedder):
    sync(_v1(), store, embedder, CFG)
    v2 = [
        # changed and *shorter*: stale trailing chunks must be removed
        make_doc("spot", {"Prices": "Spot prices now settle every five minutes."}),
        make_doc("hedge", {"Hedges": "Hedge contracts manage spot price risk for retailers. " * 6}),
        # meters removed at the source; ftr added
        make_doc("ftr", {"FTRs": "Financial transmission rights hedge locational price risk."}),
    ]
    r = sync(v2, store, embedder, CFG)
    assert r.changed == ["spot"]
    assert r.new == ["ftr"]
    assert r.deleted == ["meters"]
    assert r.unchanged == ["hedge"]

    docs = store.indexed_docs()
    assert set(docs) == {"spot", "hedge", "ftr"}
    assert docs["spot"].chunk_ids == {"spot__0000"}  # old spot__0001.. are gone
    assert docs["spot"].content_hash == v2[0].content_hash

    # and the new content is what search returns
    hits = store.search("five minutes", embedder.embed_query("five minutes"), 3, ["public"])
    assert hits[0].chunk.doc_id == "spot"
    assert "five minutes" in hits[0].chunk.text
    assert not any(h.chunk.doc_id == "meters" for h in hits)

    # idempotent after the change too
    r2 = sync(v2, store, embedder, CFG)
    assert r2.chunks_upserted == r2.chunks_deleted == 0


def test_relabelling_access_reindexes(store, embedder):
    sync(_v1(), store, embedder, CFG)
    v2 = _v1()
    v2[2] = make_doc(
        "meters",
        {"Meters": "Smart meters record consumption every half hour. " * 6},
        access=("staff",),
    )
    r = sync(v2, store, embedder, CFG)
    assert r.changed == ["meters"]
    hits = store.search("smart meters", embedder.embed_query("smart meters"), 5, ["public"])
    assert not any(h.chunk.doc_id == "meters" for h in hits)


def test_index_survives_reopen(tmp_path, embedder):
    from emrag.stores.duckdb_store import DuckDBStore

    path = str(tmp_path / "idx.duckdb")
    s1 = DuckDBStore(path)
    sync(_v1(), s1, embedder, CFG)
    s1.close()
    s2 = DuckDBStore(path)
    r = sync(_v1(), s2, embedder, CFG)
    assert r.chunks_upserted == 0
    hits = s2.search("hedge contracts", embedder.embed_query("hedge contracts"), 1, ["public"])
    assert hits[0].chunk.doc_id == "hedge"
    s2.close()
