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

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx

from emrag.sources import SourceList

log = logging.getLogger(__name__)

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
            if prev.get("etag") and (snapshot_dir / f"{doc_id}.html").exists():
                headers["If-None-Match"] = prev["etag"]
            if prev.get("last_modified_header") and (snapshot_dir / f"{doc_id}.html").exists():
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
            raw_sha = hashlib.sha256(body).hexdigest()
            if raw_sha == prev.get("raw_sha256") and (snapshot_dir / f"{doc_id}.html").exists():
                # Server ignored our conditional headers but nothing changed: don't churn git.
                report.not_modified.append(doc_id)
                continue
            (snapshot_dir / f"{doc_id}.html").write_bytes(body)
            index[doc_id] = {
                "url": src.url,
                "access": list(src.access),
                "etag": resp.headers.get("etag"),
                "last_modified_header": resp.headers.get("last-modified"),
                "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "raw_sha256": raw_sha,
            }
            report.fetched.append(doc_id)
    finally:
        if own_client:
            client.close()
        save_index(snapshot_dir, index)
    return report


def _drop(snapshot_dir: Path, index: dict[str, dict], doc_id: str) -> None:
    index.pop(doc_id, None)
    (snapshot_dir / f"{doc_id}.html").unlink(missing_ok=True)
