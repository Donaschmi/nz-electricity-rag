from pathlib import Path

from emrag.extract import extract_html, extract_markdown
from emrag.sources import doc_id_for_url

FIXTURE = Path(__file__).parent / "fixtures" / "spot-market.html"


def _extract(html=None, access=("public",)):
    return extract_html(
        html or FIXTURE.read_bytes(), doc_id="ea_spot", url="https://x.test/spot", access=access
    )


def test_doc_id_is_stable_and_azure_safe():
    url = "https://www.ea.govt.nz/industry/wholesale/spot-market/"
    assert doc_id_for_url(url) == "ea_industry_wholesale_spot-market"
    assert doc_id_for_url(url.rstrip("/")) == doc_id_for_url(url)


def test_title_sections_and_date():
    doc = _extract()
    assert doc.title == "Spot market"
    headings = [s.heading for s in doc.sections]
    assert headings == [
        "",
        "How prices are set",
        "How prices are set > Scarcity pricing",
        "Who takes part",
    ]
    assert doc.last_modified == "2026-11-12"


def test_page_chrome_is_removed():
    text = " ".join(s.text for s in _extract().sections)
    assert "Share on Facebook" not in text
    assert "Home / Industry" not in text
    assert "Copyright" not in text
    assert "trackPageView" not in text
    assert "- Prices are set at each node on the grid." in text


def test_hash_ignores_cosmetic_html_changes():
    html = FIXTURE.read_text()
    cosmetic = html.replace("trackPageView();", "trackPageView('v2');").replace(
        '<main id="main-content">', '<main id="main-content" class="theme-2026">'
    )
    assert _extract(cosmetic).content_hash == _extract(html).content_hash


def test_hash_changes_with_text_and_with_access_label():
    html = FIXTURE.read_text()
    edited = html.replace("cheapest offers first", "lowest-priced offers first")
    assert _extract(edited).content_hash != _extract(html).content_hash
    assert _extract(access=("staff",)).content_hash != _extract().content_hash


def test_markdown_front_matter(tmp_path):
    p = tmp_path / "note.md"
    p.write_text(
        "---\ntitle: Note\naccess: [staff]\nlast_modified: 2026-01-02\n---\n"
        "# Note\n\nIntro text.\n\n## Part A\n\nAlpha.\n\n### Detail\n\nBeta.\n"
    )
    doc = extract_markdown(p)
    assert doc.doc_id == "internal_note"
    assert doc.access == ("staff",)
    assert doc.last_modified == "2026-01-02"
    assert [s.heading for s in doc.sections] == ["", "Part A", "Part A > Detail"]
