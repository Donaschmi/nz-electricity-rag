import httpx

from emrag.fetch import fetch_snapshot, load_index
from emrag.sources import SourceList, WebSource


def _sources(*paths):
    return SourceList(
        web=tuple(WebSource(f"https://site.test/{p}/", ("public",)) for p in paths), local=()
    )


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fetch_conditional_gone_and_errors(tmp_path):
    def first(req):
        return httpx.Response(200, text=f"<h1>{req.url.path}</h1>", headers={"ETag": '"v1"'})

    report = fetch_snapshot(_sources("a", "b", "c"), tmp_path, client=_client(first), delay_s=0)
    assert sorted(report.fetched) == ["site_a", "site_b", "site_c"]

    def second(req):
        if req.url.path == "/a/":
            assert req.headers["If-None-Match"] == '"v1"'
            return httpx.Response(304)
        if req.url.path == "/b/":
            return httpx.Response(404)
        return httpx.Response(503)

    report = fetch_snapshot(_sources("a", "b", "c"), tmp_path, client=_client(second), delay_s=0)
    assert report.not_modified == ["site_a"]
    assert report.gone == ["site_b"]
    assert report.failed == ["site_c"]
    index = load_index(tmp_path)
    assert set(index) == {"site_a", "site_c"}  # 503 keeps the previous copy
    assert (tmp_path / "site_c.html.gz").exists()
    assert not (tmp_path / "site_b.html.gz").exists()


def test_volatile_markup_does_not_count_as_a_change(tmp_path):
    version = {"js": "site.aaa.js"}

    def handler(req):
        return httpx.Response(200, text=f'<script src="{version["js"]}"></script><p>same</p>')

    fetch_snapshot(_sources("a"), tmp_path, client=_client(handler), delay_s=0)
    version["js"] = "site.bbb.js"  # a redeploy changes the bundle hash only
    report = fetch_snapshot(_sources("a"), tmp_path, client=_client(handler), delay_s=0)
    assert report.not_modified == ["site_a"]


def test_removed_from_sources_is_dropped(tmp_path):
    ok = _client(lambda req: httpx.Response(200, text="<p>x</p>"))
    fetch_snapshot(_sources("a", "b"), tmp_path, client=ok, delay_s=0)
    report = fetch_snapshot(_sources("a"), tmp_path, client=ok, delay_s=0)
    assert report.removed_from_sources == ["site_b"]
    assert set(load_index(tmp_path)) == {"site_a"}
