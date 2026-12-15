import pytest

from emrag.retrieve import Retriever
from emrag.stores.azure_search import access_filter
from emrag.sync import sync
from tests.conftest import make_doc

SECRET = "The price spike flag is raised above 500 dollars per megawatt hour for three periods."


@pytest.fixture
def retriever(store, embedder):
    docs = [
        make_doc("public_doc", {"Spot": "Spot prices are published for every trading period."}),
        make_doc("staff_doc", {"Flags": SECRET}, access=("staff",)),
    ]
    sync(docs, store, embedder)
    return Retriever(store, embedder)


def test_public_user_never_sees_staff_chunks_even_for_exact_match(retriever):
    hits = retriever.search(SECRET, groups=[], k=10)
    assert hits, "public doc should still be returned"
    assert all("staff" not in h.chunk.access for h in hits)


def test_staff_user_sees_staff_chunks(retriever):
    hits = retriever.search(SECRET, groups=["staff"], k=10)
    assert hits[0].chunk.doc_id == "staff_doc"


def test_staff_user_still_sees_public_docs(retriever):
    hits = retriever.search("spot prices trading period", groups=["staff"], k=10)
    assert "public_doc" in {h.chunk.doc_id for h in hits}


def test_unknown_group_gets_public_only(retriever):
    hits = retriever.search(SECRET, groups=["contractors"], k=10)
    assert {h.chunk.doc_id for h in hits} == {"public_doc"}


def test_azure_filter_syntax_and_injection_guard():
    assert access_filter(["public", "staff"]) == "access/any(g: search.in(g, 'public,staff', ','))"
    with pytest.raises(ValueError):
        access_filter(["public') or true or ('"])


def test_search_endpoint_validation():
    from emrag.stores.factory import check_search_endpoint

    assert (
        check_search_endpoint("https://svc.search.windows.net/") == "https://svc.search.windows.net"
    )
    for bad in (
        "https://svc.search.windows.net/indexes",
        "https://portal.azure.com/#resource/x",
        "svc.search.windows.net",
    ):
        with pytest.raises(SystemExit):
            check_search_endpoint(bad)
