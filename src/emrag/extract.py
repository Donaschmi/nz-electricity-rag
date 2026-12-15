"""Turn raw sources (HTML pages, markdown notes) into Documents with sections and a content hash."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import Path

import yaml
from selectolax.lexbor import LexborHTMLParser as HTMLParser
from selectolax.lexbor import LexborNode as Node

from emrag.models import Document, Section

# Page chrome that is never content.
# <header>/<footer> are only dropped outside the content root: gov pages often put the
# page intro inside <main><header>.
_DROP_TAGS = "script, style, noscript, nav, aside, form, svg, iframe, button, template"
_DROP_HINTS = re.compile(
    r"breadcrumb|cookie|share|social|skip|menu|navigation|navbar|footer|sidebar|related|"
    r"subscribe|feedback|search|pagination|banner|alert-bar",
    re.I,
)
_CONTENT_ROOTS = ("main", "[role=main]", "article", "#main-content", ".main-content", "#content")
_BLOCKS = {"p", "li", "td", "th", "dt", "dd", "blockquote", "pre", "figcaption"}
_HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4}
_TITLE_SUFFIX = re.compile(r"\s*[|\-–]\s*Electricity Authority.*$", re.I)
_LAST_UPDATED = re.compile(
    r"(?:last\s+updated|last\s+modified|page\s+updated|updated)\s*:?\s*"
    r"(\d{1,2}\s+[A-Za-z]+\s+\d{4})",
    re.I,
)
_WS = re.compile(r"\s+")
# Table-of-contents headings ("On this page —") are navigation, not sections.
_SKIP_HEADINGS = re.compile(r"^(on this page|contents|in this section|related)\b", re.I)


def normalise(text: str) -> str:
    return _WS.sub(" ", text).strip()


def content_hash(title: str, access: tuple[str, ...], sections: tuple[Section, ...]) -> str:
    """Hash of everything that ends up in the index for this document.

    Computed on *extracted* text, not raw HTML, so a changed tracking script or CSS
    class does not trigger re-embedding. The access label is included so that
    re-labelling a document re-indexes it with the new permissions.
    """
    payload = json.dumps(
        {
            "title": title,
            "access": sorted(access),
            "sections": [[list(s.heading_path), s.text] for s in sections],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _parse_date(text: str | None) -> str | None:
    if not text:
        return None
    for fmt in ("%d %B %Y", "%d %b %Y"):
        try:
            return datetime.strptime(text.strip(), fmt).date().isoformat()
        except ValueError:
            pass
    return None


def _http_date(value: str | None) -> str | None:
    if not value:
        return None
    try:
        return parsedate_to_datetime(value).date().isoformat()
    except (TypeError, ValueError):
        return None


def _is_chrome(node: Node) -> bool:
    attrs = node.attributes
    hint = f"{attrs.get('class') or ''} {attrs.get('id') or ''} {attrs.get('aria-label') or ''}"
    return bool(_DROP_HINTS.search(hint))


def _has_block_ancestor(node: Node, root: Node, transparent: set[int]) -> bool:
    parent = node.parent
    while parent is not None and parent is not root:
        if parent.tag in _BLOCKS and parent.mem_id not in transparent:
            return True
        parent = parent.parent
    return False


def extract_html(
    html: str | bytes,
    *,
    doc_id: str,
    url: str,
    access: tuple[str, ...],
    last_modified_header: str | None = None,
    first_seen: str | None = None,
) -> Document:
    """Extract title, heading-scoped sections and a date.

    Date precedence: "Last updated" text on the page, then the HTTP Last-Modified
    header, then the date our fetcher first saw this version of the page.
    """
    tree = HTMLParser(html)

    title = ""
    og = tree.css_first('meta[property="og:title"]')
    if og and og.attributes.get("content"):
        title = og.attributes["content"]
    elif (h1 := tree.css_first("h1")) is not None:
        title = h1.text()
    elif (t := tree.css_first("title")) is not None:
        title = t.text()
    title = normalise(_TITLE_SUFFIX.sub("", title)) or doc_id

    root = next((n for sel in _CONTENT_ROOTS if (n := tree.css_first(sel)) is not None), None)
    root = root or tree.body or tree.root

    page_text = normalise(root.text(separator=" "))
    last_modified = _parse_date(m.group(1)) if (m := _LAST_UPDATED.search(page_text)) else None
    last_modified = last_modified or _http_date(last_modified_header) or first_seen

    doomed = list(root.css(_DROP_TAGS))
    if root.tag in ("body", "html", "-undef"):
        doomed += list(root.css("header, footer"))
    doomed += [
        n
        for n in root.css("[class], [id], [aria-label]")
        if n.tag not in ("main", "article", "body") and _is_chrome(n)
    ]
    doomed_ids = {n.mem_id for n in doomed}
    for node in doomed:
        parent, nested = node.parent, False
        while parent is not None:
            if parent.mem_id in doomed_ids:
                nested = True
                break
            parent = parent.parent
        if not nested:
            node.decompose()

    sections: list[Section] = []
    path: list[str] = []
    levels: list[int] = []
    buf: list[str] = []

    def flush() -> None:
        text = "\n".join(buf).strip()
        if text:
            sections.append(Section(heading_path=tuple(path), text=text))
        buf.clear()

    selector = ", ".join([*_HEADINGS, *_BLOCKS])
    heading_sel = ", ".join(_HEADINGS)
    # Blocks that contain headings (e.g. <li> "cards" with an <h3> inside) are treated
    # as transparent containers: their heading and paragraphs are processed one by one.
    transparent = {
        n.mem_id for n in root.css(", ".join(_BLOCKS)) if n.css_first(heading_sel) is not None
    }
    for node in root.css(selector):
        if node.tag in _HEADINGS:
            heading = normalise(node.text())
            if not heading or _SKIP_HEADINGS.match(heading):
                continue
            flush()
            level = _HEADINGS[node.tag]
            if level == 1:  # the page title, already captured
                continue
            # heading stack: a new heading closes every open heading at its level or deeper
            while levels and levels[-1] >= level:
                levels.pop()
                path.pop()
            levels.append(level)
            path.append(heading)
            continue
        if node.mem_id in transparent or _has_block_ancestor(node, root, transparent):
            continue  # nested list items etc. are already part of their parent's text
        text = normalise(node.text(separator=" "))
        if text and (not buf or buf[-1] != text) and not _LAST_UPDATED.fullmatch(text):
            buf.append(f"- {text}" if node.tag == "li" else text)
    flush()

    sections_t = tuple(sections)
    return Document(
        doc_id=doc_id,
        url=url,
        title=title,
        sections=sections_t,
        access=tuple(access),
        content_hash=content_hash(title, tuple(access), sections_t),
        last_modified=last_modified,
        source_type="web",
    )


_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
_MD_HEADING = re.compile(r"^(#{1,4})\s+(.*)$")


def extract_markdown(path: str | Path, *, default_access: tuple[str, ...] = ("staff",)) -> Document:
    """Local markdown note with YAML front matter (title, access, last_modified)."""
    path = Path(path)
    raw = path.read_text()
    meta: dict = {}
    if m := _FRONT_MATTER.match(raw):
        meta = yaml.safe_load(m.group(1)) or {}
        raw = raw[m.end() :]

    title = str(meta.get("title") or path.stem)
    access = tuple(meta.get("access") or default_access)
    sections: list[Section] = []
    heading_path: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        text = "\n".join(line for line in buf if line.strip()).strip()
        if text:
            sections.append(Section(heading_path=tuple(heading_path), text=text))
        buf.clear()

    for line in raw.splitlines():
        if hm := _MD_HEADING.match(line):
            flush()
            level = len(hm.group(1))
            if level == 1:
                title = meta.get("title") or hm.group(2).strip()
                heading_path.clear()
                continue
            heading_path[:] = heading_path[: level - 2]
            heading_path.append(hm.group(2).strip())
        else:
            buf.append(line.rstrip())
    flush()

    lm = meta.get("last_modified")
    sections_t = tuple(sections)
    return Document(
        doc_id=f"internal_{path.stem}",
        url=f"internal://{path.name}",
        title=title,
        sections=sections_t,
        access=access,
        content_hash=content_hash(title, access, sections_t),
        last_modified=str(lm) if lm else None,
        source_type="local",
    )
