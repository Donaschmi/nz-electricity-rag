"""Fetch web sources into a local snapshot directory.

The snapshot (raw HTML + index.json) is committed to the repo so that CI is
deterministic: an evaluation failure then means "retrieval got worse", never
"the website changed". The scheduled sync workflow refreshes it.

Design choices:
- Conditional GET (ETag / If-Modified-Since) so unchanged pages cost a 304.
- 404/410 means the page is gone at the source -> drop it from the snapshot,
  so the next ingest removes its chunks from the index.
- Any other error (timeout, 5xx) keeps the previous copy. A flaky network must
  never cause content to be deleted from the index.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx

from emrag.sources import SourceList

log = logging.getLogger(__name__)

# Parts of a page that change on every deploy without changing its content
# (bundle hashes, CSRF tokens, analytics): ignored when deciding "did it change?".
_VOLATILE = re.compile(
    rb"<script\b.*?</script>|<style\b.*?</style>|<link\b[^>]*>|<meta\b[^>]*>|"
    rb"<input[^>]*type=.hidden.[^>]*>",
    re.S | re.I,
)
_WS = re.compile(rb"\s+")


def page_fingerprint(body: bytes) -> str:
    """Hash of the page with volatile markup removed."""
    return hashlib.sha256(_WS.sub(b" ", _VOLATILE.sub(b"", body)).strip()).hexdigest()


def snapshot_path(snapshot_dir: Path, doc_id: str) -> Path:
    return snapshot_dir / f"{doc_id}.html.gz"


def read_snapshot(snapshot_dir: Path, doc_id: str) -> bytes:
    return gzip.decompress(snapshot_path(snapshot_dir, doc_id).read_bytes())


def write_snapshot(snapshot_dir: Path, doc_id: str, body: bytes) -> None:
    # mtime=0 makes the gzip bytes deterministic, so git only sees real changes
    snapshot_path(snapshot_dir, doc_id).write_bytes(gzip.compress(body, mtime=0))


USER_AGENT = "emrag/0.1 (portfolio RAG demo; +https://github.com/Donaschmi/nz-electricity-rag)"
INDEX_FILE = "index.json"


@dataclass
class FetchReport:
    fetched: list[str] = field(default_factory=list)
    not_modified: list[str] = field(default_factory=list)
    gone: list[str] = field(default_factory=list)
    removed_from_sources: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"fetched={len(self.fetched)} not_modified={len(self.not_modified)} "
            f"gone={len(self.gone)} removed_from_sources={len(self.removed_from_sources)} "
            f"failed={len(self.failed)}"
        )


def load_index(snapshot_dir: Path) -> dict[str, dict]:
    path = snapshot_dir / INDEX_FILE
    return json.loads(path.read_text()) if path.exists() else {}


def save_index(snapshot_dir: Path, index: dict[str, dict]) -> None:
    (snapshot_dir / INDEX_FILE).write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")


def fetch_snapshot(
    sources: SourceList,
    snapshot_dir: str | Path,
    client: httpx.Client | None = None,
    delay_s: float = 1.0,
) -> FetchReport:
    snapshot_dir = Path(snapshot_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    index = load_index(snapshot_dir)
    report = FetchReport()
    own_client = client is None
    client = client or httpx.Client(
        headers={"User-Agent": USER_AGENT}, timeout=30, follow_redirects=True
    )

    wanted = {s.doc_id: s for s in sources.web}

    # Sources removed from sources.yaml: drop them so ingest deletes their chunks.
    for doc_id in sorted(set(index) - set(wanted)):
        _drop(snapshot_dir, index, doc_id)
        report.removed_from_sources.append(doc_id)

    try:
        for i, (doc_id, src) in enumerate(wanted.items()):
            if i and delay_s:
                time.sleep(delay_s)  # be polite to a public-sector website
            prev = index.get(doc_id, {})
            headers = {}
            have_copy = snapshot_path(snapshot_dir, doc_id).exists()
            if prev.get("etag") and have_copy:
                headers["If-None-Match"] = prev["etag"]
            if prev.get("last_modified_header") and have_copy:
                headers["If-Modified-Since"] = prev["last_modified_header"]
            try:
                resp = client.get(src.url, headers=headers)
            except httpx.HTTPError as exc:
                log.warning("fetch failed for %s: %s (keeping previous copy)", src.url, exc)
                report.failed.append(doc_id)
                continue

            if resp.status_code == 304:
                report.not_modified.append(doc_id)
                continue
            if resp.status_code in (404, 410):
                _drop(snapshot_dir, index, doc_id)
                report.gone.append(doc_id)
                continue
            if resp.status_code != 200:
                log.warning("HTTP %s for %s (keeping previous copy)", resp.status_code, src.url)
                report.failed.append(doc_id)
                continue

            body = resp.content
            fingerprint = page_fingerprint(body)
            if fingerprint == prev.get("fingerprint") and have_copy:
                # No conditional-GET support (or only volatile markup changed): keep the
                # stored copy so git history only records real content changes.
                report.not_modified.append(doc_id)
                continue
            write_snapshot(snapshot_dir, doc_id, body)
            index[doc_id] = {
                "url": src.url,
                "access": list(src.access),
                "etag": resp.headers.get("etag"),
                "last_modified_header": resp.headers.get("last-modified"),
                # when this version of the page was first seen (the site publishes no dates)
                "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "fingerprint": fingerprint,
            }
            report.fetched.append(doc_id)
    finally:
        if own_client:
            client.close()
        save_index(snapshot_dir, index)
    return report


def _drop(snapshot_dir: Path, index: dict[str, dict], doc_id: str) -> None:
    index.pop(doc_id, None)
    snapshot_path(snapshot_dir, doc_id).unlink(missing_ok=True)
