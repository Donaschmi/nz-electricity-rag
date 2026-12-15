"""Reads sources.yaml: the explicit list of what should be in the index."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import yaml


@dataclass(frozen=True)
class WebSource:
    url: str
    access: tuple[str, ...]

    @property
    def doc_id(self) -> str:
        return doc_id_for_url(self.url)


@dataclass(frozen=True)
class LocalSource:
    path: Path
    glob: str


@dataclass(frozen=True)
class SourceList:
    web: tuple[WebSource, ...]
    local: tuple[LocalSource, ...]


def doc_id_for_url(url: str) -> str:
    """Stable, human-readable document id derived from the URL path.

    https://www.ea.govt.nz/industry/wholesale/spot-market/ -> ea_industry_wholesale_spot-market
    Only [A-Za-z0-9_-] so it is also a valid Azure AI Search key prefix.
    """
    parsed = urlparse(url)
    host = parsed.netloc.removeprefix("www.").split(".")[0]
    parts = [p for p in parsed.path.split("/") if p]
    raw = "_".join([host, *parts])
    return "".join(c if c.isalnum() or c in "_-" else "-" for c in raw)


def load_sources(path: str | Path) -> SourceList:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    default_access = tuple(cfg.get("defaults", {}).get("access", ["public"]))
    web = []
    for entry in cfg.get("web", []) or []:
        if isinstance(entry, str):
            web.append(WebSource(url=entry, access=default_access))
        else:
            web.append(
                WebSource(url=entry["url"], access=tuple(entry.get("access", default_access)))
            )
    local = tuple(
        LocalSource(path=path.parent / e["path"], glob=e.get("glob", "*.md"))
        for e in cfg.get("local", []) or []
    )
    ids = [w.doc_id for w in web]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"Duplicate document ids in {path}: {sorted(dupes)}")
    return SourceList(web=tuple(web), local=local)
