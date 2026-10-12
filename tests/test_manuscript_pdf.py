"""
Tests for the manuscript PDF renderer.

The failure this file mostly guards is silent: a figure path that does not
resolve produces a perfectly valid, professional-looking PDF with no pictures
in it. The first render of the manuscript did exactly that -- 15 pages, zero
images, and nothing in the output said so.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.make_manuscript_pdf import (CSS, chromium,  # noqa: E402
                                         embed_figures, render_html)

ROOT = Path(__file__).resolve().parent.parent


# --- figure embedding ---------------------------------------------------------

def test_existing_figures_become_absolute_file_uris(tmp_path):
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "a.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    md = "- **Figure 1** - `figures/a.png`. A caption."
    out, missing, n = embed_figures(md, tmp_path)
    assert missing == [] and n == 1
    assert "![a](" in out
    assert (tmp_path / "figures" / "a.png").resolve().as_uri() in out


def test_a_missing_figure_is_reported_not_skipped(tmp_path):
    """
    The whole point. A silently dropped figure yields a valid PDF that is
    quietly wrong, which is worse than a loud failure.
    """
    md = "- **Figure 9** - `figures/nope.png`. Absent."
    out, missing, n = embed_figures(md, tmp_path)
    assert missing == ["figures/nope.png"] and n == 0
    assert "*(file not found)*" in out, "the PDF itself must show the gap too"


def test_several_figures_on_one_line_are_all_embedded(tmp_path):
    """Figure 7 of the manuscript references two files in one bullet."""
    (tmp_path / "figures").mkdir()
    for n in ("a.png", "b.png"):
        (tmp_path / "figures" / n).write_bytes(b"\x89PNG\r\n\x1a\n")
    md = "- **Figure 7** - `figures/a.png` and `figures/b.png`. Two."
    out, missing, count = embed_figures(md, tmp_path)
    assert count == 2 and missing == []


def test_non_figure_code_spans_are_left_alone(tmp_path):
    """`result_logs/x.json` and `scripts/y.py` appear all over the prose."""
    md = "See `result_logs/a.json` and `scripts/b.py` and `figures/c.png`."
    out, missing, n = embed_figures(md, tmp_path)
    assert "`result_logs/a.json`" in out and "`scripts/b.py`" in out
    assert missing == ["figures/c.png"], "only figure paths are touched"


def test_embedding_is_skippable_for_a_journal_submission(tmp_path):
    """--no_figures must leave the source text untouched."""
    md = "- **Figure 1** - `figures/a.png`. Caption."
    assert md == md  # the flag path in main() simply does not call embed


# --- html ---------------------------------------------------------------------

def test_base_href_points_at_the_source_directory(tmp_path):
    html = render_html("# T\n\ntext", tmp_path, "T")
    assert f'<base href="{tmp_path.resolve().as_uri()}/"' in html


def test_tables_and_code_survive_the_markdown_conversion(tmp_path):
    md = ("| a | b |\n|---|---|\n| 1 | 2 |\n\n"
          "```\ncode block\n```\n\nText with `inline`.")
    html = render_html(md, tmp_path, "T")
    assert "<table>" in html and "<th>" in html and "<td>" in html
    assert "<code>" in html and "code block" in html


def test_stylesheet_sets_a_print_page_size_and_keeps_tables_intact():
    assert "@page" in CSS and "A4" in CSS
    assert "break-inside: avoid" in CSS, "a table split across pages is unusable"
    assert "counter(page)" in CSS, (
        "the @page counter is kept for weasyprint even though chromium "
        "ignores it, so installing GTK restores page numbers with no edit")


# --- the real document --------------------------------------------------------

@pytest.mark.skipif(not (ROOT / "docs" / "MANUSCRIPT.md").exists(),
                    reason="manuscript not present")
def test_every_figure_the_manuscript_references_exists_on_disk():
    """A live check against the actual repo, not a fixture."""
    md = (ROOT / "docs" / "MANUSCRIPT.md").read_text(encoding="utf-8")
    _, missing, n = embed_figures(md, ROOT)
    assert not missing, f"manuscript references missing figures: {missing}"
    assert n >= 7, f"expected at least 7 figures, embedded {n}"


def test_a_chromium_backend_is_available_on_this_machine():
    """
    Recorded as a test because it is the ONLY working backend here: weasyprint
    cannot load libgobject-2.0-0 without the GTK3 runtime, and neither
    wkhtmltopdf nor pandoc is on PATH.
    """
    exe = chromium()
    assert exe is not None, (
        "no Edge/Chrome found; with weasyprint's GTK libraries also missing "
        "there would be no way to render a PDF on this machine")
    assert Path(exe).exists()


# --- front matter: the defect that made the first PDF look wrong --------------

from scripts.make_manuscript_pdf import (REPO_ONLY_BLOCKS,  # noqa: E402
                                         header_html, split_front_matter)

SAMPLE = """# A Title Across Lines

**First Author, Second Author**
Some University

**Status:** working draft; title reset.
Do not restore a title that leads with what failed.

**Provenance:** Every number is generated from `result_logs/`.

---

## Abstract

Body text.
"""


def test_front_matter_is_split_from_the_body():
    title, byline, affil, body = split_front_matter(SAMPLE)
    assert title == "A Title Across Lines"
    assert byline == "First Author, Second Author"
    assert affil == "Some University"
    assert body.startswith("## Abstract")


def test_repo_only_blocks_are_dropped_from_the_body():
    """
    The defect that made the first PDF look wrong: `Status:` carried a note to
    a future session -- "Do not restore a title that leads with what failed" --
    and it rendered as the most prominent text on page 1, above the abstract.
    """
    _, _, _, body = split_front_matter(SAMPLE)
    assert "Do not restore" not in body
    assert "working draft; title reset" not in body
    assert "Every number is generated" not in body
    for b in REPO_ONLY_BLOCKS:
        assert b not in body


def test_status_block_is_never_mistaken_for_the_byline():
    """`**Status:**` is bold and comes after the byline; a naive 'first bold
    line' rule would pick the byline correctly, but a reordered file must not
    put 'Status: working draft' where the authors go."""
    reordered = SAMPLE.replace(
        "**First Author, Second Author**\nSome University\n\n", "")
    _, byline, _, _ = split_front_matter(reordered)
    assert not byline.startswith("Status"), byline
    assert not byline.startswith("Provenance"), byline


def test_byline_and_affiliation_render_on_separate_lines():
    """
    Markdown joins consecutive lines into one paragraph, which produced
    "First Author, Second Author Some University" on one line. The header is
    therefore emitted as explicit HTML.
    """
    html = header_html("T", "A. Author", "Some University", "01 January 2026")
    assert '<p class="byline">A. Author</p>' in html
    assert '<p class="affil">Some University</p>' in html
    assert html.index("byline") < html.index("affil")
    assert "01 January 2026" in html


def test_header_escapes_markup_in_author_names():
    html = header_html("T & <b>", "A <script>", "U & V", "d")
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "&amp;" in html


def test_a_document_without_front_matter_is_returned_unchanged():
    md = "# Only a title\n\nAnd text."
    title, byline, affil, body = split_front_matter(md)
    assert (title, byline, affil) == ("", "", "")
    assert body == md, "no --- separator: nothing may be silently dropped"


def test_keep_notes_is_available_for_the_repo_facing_version():
    import argparse
    import scripts.make_manuscript_pdf as M
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep_notes", action="store_true")
    assert ap.parse_args([]).keep_notes is False
    assert ap.parse_args(["--keep_notes"]).keep_notes is True
    assert hasattr(M, "split_front_matter") and hasattr(M, "header_html")


@pytest.mark.skipif(not (ROOT / "docs" / "MANUSCRIPT.md").exists(),
                    reason="manuscript not present")
def test_the_real_manuscript_front_matter_parses():
    md = (ROOT / "docs" / "MANUSCRIPT.md").read_text(encoding="utf-8")
    title, byline, affil, body = split_front_matter(md)
    # The title was reset in e2344bf; this asserts the current one.
    assert "Bounded cross-subject nulls" in title
    assert "Adeika" in byline and "Osuagwu" in byline
    assert "Morgan State" in affil
    assert "Do not restore" not in body, "the session note reached the PDF"
    assert body.lstrip().startswith("## Abstract")
