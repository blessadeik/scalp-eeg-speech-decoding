#!/usr/bin/env python3
"""
Render docs/MANUSCRIPT.md to a typeset PDF in docs/manuscript/.

WHY THIS EXISTS RATHER THAN REUSING live_report.py
---------------------------------------------------
`scripts/live_report.py::html_to_pdf` tries weasyprint, then wkhtmltopdf, then
pandoc. On this machine all three fail: weasyprint is installed but cannot load
`libgobject-2.0-0` (it needs the GTK3 runtime, which is not a pip install on
Windows), and neither wkhtmltopdf nor pandoc is on PATH. So the live report has
never produced a PDF here.

Headless Chromium does work, is already present as both Edge and Chrome, needs
no installation, and renders better than wkhtmltopdf. `pdf_backends()` is
written so `live_report.py` can import and reuse it.

ONE LIMITATION, STATED RATHER THAN HIDDEN
------------------------------------------
Chromium's `--print-to-pdf` cannot place CSS counters in page margin boxes, so
this route produces **no page numbers**. The alternatives are its built-in
header/footer, which stamps the `file:///C:/...` URL across the bottom of every
page, or installing the GTK3 runtime so weasyprint works -- weasyprint honours
`@page` counters properly. The `@page` rules below are written for weasyprint
so that if GTK is ever installed the page numbers appear with no further work.

Usage
-----
    python scripts/make_manuscript_pdf.py
    python scripts/make_manuscript_pdf.py --source docs/MANUSCRIPT.md
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CHROMIUM_CANDIDATES = [
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
]

CSS = """
@page {
  size: A4;
  margin: 22mm 20mm 22mm 20mm;
  /* Honoured by weasyprint; Chromium ignores margin boxes, so this route
     silently produces no page numbers. See the module docstring. */
  @bottom-center { content: counter(page); font: 9pt Georgia, serif;
                   color: #555; }
}
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body {
  font: 10.5pt/1.55 Georgia, "Times New Roman", serif;
  color: #111; max-width: 100%; margin: 0;
  hyphens: auto; text-align: justify;
}
h1 { font-size: 19pt; line-height: 1.25; margin: 0 0 4pt; text-align: left;
     font-weight: 600; }
h2 { font-size: 13pt; margin: 20pt 0 5pt; text-align: left; font-weight: 600;
     border-bottom: 0.6pt solid #ccc; padding-bottom: 2pt;
     break-after: avoid; }
h3 { font-size: 11pt; margin: 13pt 0 3pt; text-align: left; font-weight: 600;
     break-after: avoid; }
h4 { font-size: 10.5pt; margin: 10pt 0 2pt; text-align: left;
     font-style: italic; break-after: avoid; }
p { margin: 0 0 6pt; orphans: 3; widows: 3; }
strong { font-weight: 600; }
em { font-style: italic; }
code { font: 9pt "Consolas", "Courier New", monospace;
       background: #f4f4f4; padding: 0.5pt 2pt; border-radius: 2pt; }
pre { font: 8.5pt/1.35 "Consolas", monospace; background: #f7f7f7;
      border: 0.5pt solid #ddd; border-radius: 3pt; padding: 6pt;
      overflow-x: auto; white-space: pre-wrap; word-wrap: break-word;
      break-inside: avoid; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0 10pt;
        font-size: 8.5pt; break-inside: avoid; }
th, td { border: 0.5pt solid #bbb; padding: 3pt 5pt; text-align: left;
         vertical-align: top; }
th { background: #eee; font-weight: 600; }
tr:nth-child(even) td { background: #fafafa; }
blockquote { margin: 8pt 0; padding: 4pt 10pt; border-left: 2.5pt solid #bbb;
             color: #333; background: #fafafa; }
hr { border: none; border-top: 0.5pt solid #ccc; margin: 14pt 0; }
img { max-width: 100%; height: auto; display: block; margin: 8pt auto;
      break-inside: avoid; }
ul, ol { margin: 0 0 6pt; padding-left: 18pt; }
li { margin-bottom: 2pt; }
a { color: #16447a; text-decoration: none; }
header { margin: 0 0 6pt; }
.byline { font-size: 11.5pt; text-align: left; margin: 8pt 0 1pt;
          font-weight: 600; }
.affil { font-size: 10pt; text-align: left; margin: 0 0 1pt; color: #333;
         font-style: italic; }
.draft { font-size: 9pt; text-align: left; margin: 2pt 0 0; color: #666; }
.figcaption { font-size: 8.5pt; color: #333; text-align: left;
              margin: -2pt 0 10pt; }
table + p em, p > em:only-child { font-size: 8.5pt; color: #333; }
header hr { margin: 10pt 0 14pt; }
"""


def chromium() -> Optional[str]:
    for name in ("msedge", "chrome", "chromium"):
        found = shutil.which(name)
        if found:
            return found
    for p in CHROMIUM_CANDIDATES:
        if Path(p).exists():
            return p
    return None


def _chromium_pdf(html: Path, pdf: Path, exe: str) -> None:
    with tempfile.TemporaryDirectory() as prof:
        subprocess.run(
            [exe, "--headless=new", "--disable-gpu", "--no-sandbox",
             f"--user-data-dir={prof}",
             "--no-pdf-header-footer",
             "--run-all-compositor-stages-before-draw",
             "--virtual-time-budget=10000",
             f"--print-to-pdf={pdf}", html.resolve().as_uri()],
            check=True, capture_output=True, timeout=240)
    if not pdf.exists() or pdf.stat().st_size < 1000:
        raise RuntimeError("chromium produced no usable PDF")


def pdf_backends(html: Path, pdf: Path) -> str:
    """
    Render `html` to `pdf`. Returns the backend name, raises if all fail.

    Chromium is tried FIRST rather than last, unlike live_report.py's order:
    on this machine it is the only one that works, and where weasyprint also
    works Chromium still renders tables and page breaks more predictably.
    """
    errors: List[str] = []

    exe = chromium()
    if exe:
        try:
            _chromium_pdf(html, pdf, exe)
            return f"chromium ({Path(exe).name})"
        except Exception as e:                                   # noqa: BLE001
            errors.append(f"chromium: {str(e)[:200]}")
    else:
        errors.append("chromium: no Edge/Chrome found")

    try:
        from weasyprint import HTML
        HTML(filename=str(html)).write_pdf(str(pdf))
        return "weasyprint"
    except Exception as e:                                       # noqa: BLE001
        errors.append(f"weasyprint: {str(e)[:200]}")

    for tool, cmd in (
        ("wkhtmltopdf", ["wkhtmltopdf", "--enable-local-file-access",
                         "--quiet", "--page-size", "A4", str(html), str(pdf)]),
        ("pandoc", ["pandoc", str(html), "-o", str(pdf)]),
    ):
        if shutil.which(tool):
            try:
                subprocess.run(cmd, check=True, capture_output=True,
                               timeout=240)
                return tool
            except Exception as e:                               # noqa: BLE001
                errors.append(f"{tool}: {str(e)[:200]}")

    raise RuntimeError("no PDF backend succeeded:\n  " + "\n  ".join(errors))


import re as _re  # noqa: E402

FIG_RE = _re.compile(r"`(figures/[\w.\-]+\.(?:png|jpg|jpeg|svg))`")

# Front-matter blocks that exist for people working in the repository and have
# no business in a manuscript PDF. `Status:` currently carries the sentence
# "Do not restore a title that leads with what failed" -- a note to a future
# session -- and `Provenance:` tells the reader to regenerate rather than edit.
# Both rendered as the most prominent text on page 1.
REPO_ONLY_BLOCKS = ("Status:", "Provenance:")


def split_front_matter(md_text: str) -> Tuple[str, str, str, str]:
    """
    Return (title, byline, affiliation, body).

    Markdown joins consecutive lines into one paragraph, so the author line and
    the affiliation below it render as `Adeika, Osuagwu Morgan State
    University`. They are therefore lifted out and emitted as explicit HTML
    rather than left to the converter.
    """
    lines = md_text.splitlines()
    try:
        cut = next(i for i, l in enumerate(lines) if l.strip() == "---")
    except StopIteration:
        return "", "", "", md_text

    head, body = lines[:cut], lines[cut + 1:]
    title = byline = affil = ""
    for i, l in enumerate(head):
        s = l.strip()
        if s.startswith("# ") and not title:
            title = s[2:].strip()
        elif s.startswith("**") and not byline and not any(
                s.startswith(f"**{b}") for b in REPO_ONLY_BLOCKS):
            byline = s.strip("*").strip()
            nxt = head[i + 1].strip() if i + 1 < len(head) else ""
            if nxt and not nxt.startswith("**"):
                affil = nxt
    return title, byline, affil, "\n".join(body).lstrip("\n")


def header_html(title: str, byline: str, affil: str, draft_date: str) -> str:
    esc = (lambda s: s.replace("&", "&amp;").replace("<", "&lt;")
           .replace(">", "&gt;"))
    parts = [f"<h1>{esc(title)}</h1>"]
    if byline:
        parts.append(f'<p class="byline">{esc(byline)}</p>')
    if affil:
        parts.append(f'<p class="affil">{esc(affil)}</p>')
    parts.append(f'<p class="draft">Working draft &mdash; {draft_date}</p>')
    parts.append("<hr>")
    return "<header>" + "".join(parts) + "</header>"


def embed_figures(md_text: str, root: Path) -> Tuple[str, List[str], int]:
    """
    Turn the Figures section's path references into embedded images.

    The manuscript lists figures as captions plus a backticked path, which is
    correct for a journal submission where figures travel as separate files but
    useless in a review PDF -- the reader gets seven captions and no pictures.

    Paths are rewritten to absolute file:// URIs rather than made relative,
    because the base href points at the source file's directory and every
    figure path in the document is written relative to the REPO ROOT. Getting
    that wrong yields a silently image-free PDF, which is exactly what the
    first render produced.

    Returns (text, missing_paths, n_embedded). A missing figure is reported,
    never skipped quietly.
    """
    missing: List[str] = []
    embedded = 0

    def repl(m):
        nonlocal embedded
        rel = m.group(1)
        path = root / rel
        if not path.exists():
            missing.append(rel)
            return f"`{rel}` *(file not found)*"
        embedded += 1
        return (f"`{rel}`\n\n  ![{Path(rel).stem}]"
                f"({path.resolve().as_uri()})\n")

    return FIG_RE.sub(repl, md_text), missing, embedded


TABLE_RE = _re.compile(r"^<!--\s*table:\s*([\w.\-]+)\s*-->\s*$", _re.M)
FIGURE_RE = _re.compile(
    r"^<!--\s*figure:\s*([\w.\-]+?)\s*(?:\|\s*(.*?))?\s*-->\s*$", _re.M)


def resolve_includes(md_text: str, root: Path) -> Tuple[str, List[str], int,
                                                        int]:
    """
    Expand `<!--table: name-->` and `<!--figure: name | caption-->`.

    The manuscript previously cited its tables as `Table 2
    (\\`table2_content.csv\\`)` and never showed them, which is correct for a
    repository -- the CSVs are generated and carry a run_id per cell -- and
    useless in a paper. A reviewer needs the numbers on the page, and a
    filename in the prose reads as an unfinished draft.

    Resolving at RENDER time rather than pasting the tables into the source
    keeps the generated files as the single source of truth: regenerate the
    CSVs and the PDF follows, with no chance of the prose and the table
    drifting apart.

    Returns (text, missing, n_tables, n_figures). Missing includes are
    reported, never dropped silently.
    """
    missing: List[str] = []
    n_tab = n_fig = 0

    def table(m):
        nonlocal n_tab
        name = m.group(1)
        for cand in (root / "result_logs" / "manuscript" / f"{name}.md",
                     root / "result_logs" / "manuscript" / name):
            if cand.exists():
                n_tab += 1
                return "\n" + cand.read_text(encoding="utf-8").strip() + "\n"
        missing.append(f"table {name}")
        return f"\n*[table `{name}` not found]*\n"

    def figure(m):
        nonlocal n_fig
        name, cap = m.group(1), (m.group(2) or "").strip()
        stem = name if name.endswith((".png", ".jpg", ".svg")) else name + ".png"
        p = root / "figures" / stem
        if not p.exists():
            missing.append(f"figure {stem}")
            return f"\n*[figure `{stem}` not found]*\n"
        n_fig += 1
        block = f"\n![{Path(stem).stem}]({p.resolve().as_uri()})\n"
        if cap:
            block += f"\n<p class=\"figcaption\">{cap}</p>\n"
        return block

    md_text = TABLE_RE.sub(table, md_text)
    md_text = FIGURE_RE.sub(figure, md_text)
    return md_text, missing, n_tab, n_fig


def render_html(md_text: str, base: Path, title: str,
                head: str = "") -> str:
    import markdown
    body = markdown.markdown(
        md_text, extensions=["tables", "fenced_code", "toc", "sane_lists",
                             "attr_list"],
        output_format="html5")
    # A <base> so the manuscript's relative figure paths resolve from the
    # source file's own directory rather than from the temp file.
    return (f"<!DOCTYPE html><html lang=\"en\"><head>"
            f"<meta charset=\"utf-8\">"
            f"<base href=\"{base.resolve().as_uri()}/\">"
            f"<title>{title}</title><style>{CSS}</style></head>"
            f"<body>{head}{body}</body></html>")


def main(a) -> int:
    src = Path(a.source)
    if not src.is_absolute():
        src = PROJECT_ROOT / src
    if not src.exists():
        print(f"missing {src}", file=sys.stderr)
        return 1

    out_dir = PROJECT_ROOT / a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / (src.stem + ".pdf")
    html_path = out_dir / (src.stem + ".html")

    md_text = src.read_text(encoding="utf-8")
    title, byline, affil, body_md = split_front_matter(md_text)
    if a.keep_notes:
        head = ""
    else:
        # Drop the repo-only Status/Provenance blocks with the rest of the
        # front matter, and rebuild the header as explicit HTML so the byline
        # and affiliation do not merge into one line.
        md_text = body_md
        head = header_html(title, byline, affil, time.strftime("%d %B %Y"))
    md_text, inc_missing, n_tab, n_fig = resolve_includes(md_text,
                                                         PROJECT_ROOT)
    missing: List[str] = list(inc_missing)
    embedded = 0
    if not a.no_figures:
        md_text, more, embedded = embed_figures(md_text, PROJECT_ROOT)
        missing += more
    html = render_html(md_text, src.parent, title, head)
    html_path.write_text(html, encoding="utf-8")

    t0 = time.time()
    # Render to a temp file first, then replace, so an interrupted run never
    # leaves a truncated PDF where a readable one was.
    tmp = out_dir / f".{pdf.name}.tmp"
    backend = pdf_backends(html_path, tmp)
    tmp.replace(pdf)

    data = pdf.read_bytes()
    ok = data.startswith(b"%PDF") and data.rstrip().endswith(b"%%EOF")
    print(f"backend  : {backend}")
    print(f"source   : {src.relative_to(PROJECT_ROOT)}  "
          f"({len(md_text.splitlines())} lines)")
    print(f"html     : {html_path.relative_to(PROJECT_ROOT)}")
    print(f"PDF      : {pdf.relative_to(PROJECT_ROOT)}  "
          f"({len(data) / 1024:.0f} KB, {time.time() - t0:.1f}s)")
    print(f"includes : {n_tab} tables, {n_fig} inline figures")
    print(f"figures  : {embedded} embedded"
          + (f", {len(missing)} MISSING" if missing else ""))
    for m in missing:
        print(f"  MISSING FIGURE: {m}")
    print(f"valid    : {'yes' if ok else 'NO -- truncated or not a PDF'}")
    if backend.startswith("chromium"):
        print("note     : chromium cannot place CSS counters in page margin "
              "boxes, so this PDF has NO PAGE NUMBERS. Install the GTK3 "
              "runtime to enable weasyprint, which honours the @page rules "
              "already in this script.")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="docs/MANUSCRIPT.md")
    ap.add_argument("--out_dir", default="docs/manuscript")
    ap.add_argument("--keep_notes", action="store_true",
                    help="keep the repo-only Status/Provenance front matter, "
                         "which is written for people editing the repository "
                         "and not for readers")
    ap.add_argument("--no_figures", action="store_true",
                    help="list figure paths instead of embedding them, as a "
                         "journal submission would")
    raise SystemExit(main(ap.parse_args()))
