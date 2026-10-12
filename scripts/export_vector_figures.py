#!/usr/bin/env python3
"""
Export Paper A's figures as vector PDF for journal submission.

WHY THIS EXISTS
---------------
IOP prefers vector EPS or PDF to raster images. Paper A's figures are drawn by
seven report generators, all of which save PNG. Rather than edit seven
generators to save a second format, this script re-runs each one with
`Figure.savefig` wrapped, so that every PNG a generator writes for Paper A is
ALSO written as PDF from the same figure object. The generators are not
modified; their PNGs and reports are regenerated exactly as a normal run would.

Text in the PDFs is embedded as TrueType (fonttype 42) rather than matplotlib's
default Type 3, which production systems handle more reliably. Raster content
such as heatmap cells stays at the dpi each generator already requests.

Figure 1 is hand-authored SVG. It is rendered by headless Chromium onto a page
exactly 150 mm wide, IOP's double-column width, so the file itself records the
size it was designed for.

    python scripts/export_vector_figures.py
"""
from __future__ import annotations

import re
import runpy
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / "figures"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

# Generator -> the Paper A figures it draws (file stems).
GENERATORS = {
    "make_manuscript_assets.py": ["fig_manuscript_headline"],
    "make_pairwise_battery_report.py": ["fig_pairwise_battery"],
    "make_per_word_report.py": ["fig_per_word_pairwise", "fig_per_word_confusion"],
    "make_project_status_report.py": ["fig_status_c8",
                                      "fig_status_detection_floor",
                                      "fig_status_capacity"],
    "make_s17_report.py": ["fig_s17_spoken_validation"],
    "make_transfer_report.py": ["fig_s7_transfer_matrix"],
    "make_sliding_window_report.py": ["fig_s10_sliding_window"],
}
WANTED = {stem for stems in GENERATORS.values() for stem in stems}

# IOP double-column figure width.
WIDTH_MM = 150.0

_original_savefig = Figure.savefig
_written: set[Path] = set()


def _savefig_also_pdf(self, fname, *args, **kwargs):
    _original_savefig(self, fname, *args, **kwargs)
    path = Path(str(fname))
    if path.suffix.lower() == ".png" and path.stem in WANTED:
        pdf = path.with_suffix(".pdf")
        with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
            _original_savefig(self, pdf, *args, **kwargs)
        _written.add(pdf.resolve())


def run_generators() -> int:
    failures = 0
    Figure.savefig = _savefig_also_pdf
    try:
        for script, stems in GENERATORS.items():
            path = ROOT / "scripts" / script
            saved_argv = sys.argv
            sys.argv = [str(path)]
            try:
                runpy.run_path(str(path), run_name="__main__")
            except SystemExit as exc:
                if exc.code not in (0, None):
                    print(f"  {script} exited with {exc.code}", file=sys.stderr)
                    failures += 1
            finally:
                sys.argv = saved_argv
            for stem in stems:
                ok = (FIGS / f"{stem}.pdf").resolve() in _written
                print(f"  {'ok     ' if ok else 'MISSING'} {stem}.pdf   <- {script}")
                failures += 0 if ok else 1
    finally:
        Figure.savefig = _original_savefig
    return failures


def export_figure1() -> bool:
    from make_manuscript_pdf import pdf_backends

    svg_path = FIGS / "fig_methodology_protocol.svg"
    out = FIGS / "fig_methodology_protocol.pdf"
    svg = svg_path.read_text(encoding="utf-8")
    box = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg)
    width, height = float(box.group(1)), float(box.group(2))
    height_mm = WIDTH_MM * height / width
    sized = re.sub(r'width="[\d.]+" height="[\d.]+"',
                   f'width="{WIDTH_MM}mm" height="{height_mm:.2f}mm"', svg, count=1)
    page = ("<!DOCTYPE html><html><head><meta charset='utf-8'><style>"
            f"@page {{ size: {WIDTH_MM}mm {height_mm:.2f}mm; margin: 0; }}"
            "html, body { margin: 0; padding: 0; } svg { display: block; }"
            "</style></head><body>" + sized + "</body></html>")
    with tempfile.TemporaryDirectory() as tmp:
        html = Path(tmp) / "figure1.html"
        html.write_text(page, encoding="utf-8")
        backend = pdf_backends(html, out)

    data = out.read_bytes()
    media = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", data)
    w_mm = float(media.group(1)) / 72 * 25.4 if media else 0.0
    h_mm = float(media.group(2)) / 72 * 25.4 if media else 0.0
    print(f"  Figure 1 -> {out.name} via {backend}: page {w_mm:.1f} x {h_mm:.1f} mm "
          f"(intended {WIDTH_MM:.0f} x {height_mm:.1f} mm)")
    return abs(w_mm - WIDTH_MM) < 1.5


def main() -> int:
    print("matplotlib figures, re-running their generators:")
    failures = run_generators()
    print()
    print("hand-authored Figure 1, at double-column width:")
    if not export_figure1():
        print("  Figure 1 page size is not 150 mm wide", file=sys.stderr)
        failures += 1
    print()
    print(f"failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
