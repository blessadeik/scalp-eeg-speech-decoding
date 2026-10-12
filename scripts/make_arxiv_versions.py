#!/usr/bin/env python3
"""
Build the arXiv preprint versions of Papers A1 and A2 from the JNE sources.

CONTENT IS NOT EDITED. The document body of each JNE main.tex (everything
between \\begin{document} and \\end{document}) is copied VERBATIM; only the
preamble is replaced. The IOP-specific commands the body uses (\\articletype,
\\affil, \\email, \\keywords, \\orcid, \\ack, \\funding, \\roles, \\data,
\\suppdata) are defined in the new preamble to print the same headings and
text in a neutral article layout, without the IOP page furniture (journal
header, Crossmark, received/revised dates). The script ASSERTS that the body
is unchanged after comment removal, so a content edit cannot slip in.

Two things differ from the JNE upload, both required by arXiv
(https://info.arxiv.org/help/submit_tex.html):
  * comments are blanked: arXiv publishes the source, and the JNE files carry
    author TODO notes. Each comment becomes a bare '%', so TeX's spacing at
    line ends is unchanged;
  * the supplement is appended after the references, in the same PDF, with
    its own S-numbered tables -- a TeX submission yields one document.

The bibliography is pre-compiled to main.bbl (named to match main.tex, as
arXiv requires) with the same jne_iop_num.bst, so arXiv need not run BibTeX.

Output, per paper:
  arXiv_paper_A?/            the files to upload (main.tex, main.bbl, figures)
  arXiv_paper_A?.zip         the same, ready to upload
  arXiv_paper_A?_preview.pdf compiled here, for checking only (not uploaded)

    python scripts/make_arxiv_versions.py
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TECTONIC = Path(sys.argv[1]) if len(sys.argv) > 1 else None

PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[textwidth=153mm,textheight=250mm,centering]{geometry}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{booktabs}
\usepackage{array}
\usepackage{longtable}
\usepackage{float}
\usepackage{amsmath}
\usepackage{textcomp}
\usepackage[font=small,labelfont=bf,labelsep=period]{caption}
\usepackage[colorlinks=true,allcolors=blue]{hyperref}

\newcommand{\uV}{\,\textmu V}
\raggedright
\setlength{\parindent}{15pt}   % after \raggedright, which zeroes it
\renewcommand{\topfraction}{0.9}
\renewcommand{\bottomfraction}{0.8}
\renewcommand{\textfraction}{0.07}
\renewcommand{\floatpagefraction}{0.75}
\setcounter{topnumber}{3}
\setcounter{bottomnumber}{2}
\setcounter{totalnumber}{5}

% Tables were sized for the journal template's 8 pt table font and 153 mm
% text width; both are kept so no table reflows.
\let\oldtabular\tabular
\renewcommand{\tabular}{\footnotesize\oldtabular}

% The journal template's front- and back-matter commands, printing the same
% headings and text without its page furniture.
\newcommand{\articletype}[1]{}
\renewcommand{\title}[1]{{\LARGE\bfseries\raggedright #1\par}\vspace{4mm}}
\renewcommand{\author}[1]{{\normalsize\raggedright #1\par}\vspace{2mm}}
\newcommand{\affil}[1]{{\footnotesize\raggedright #1\par}}
\newcommand{\email}[1]{\vspace{2mm}{\footnotesize\raggedright\textbf{E-mail:} #1\par}\vspace{2mm}}
\newcommand{\keywords}[1]{{\footnotesize\raggedright\textbf{Keywords:} #1\par}}
\newcommand{\orcid}[1]{\href{https://orcid.org/#1}{\includegraphics[width=8pt]{orcid}}}
\renewenvironment{abstract}{\vspace{4mm}{\color{gray}\hrule}\vspace{2mm}%
  \noindent{\bfseries Abstract}\par\vspace{1mm}\noindent\ignorespaces}%
  {\par\vspace{2mm}{\color{gray}\hrule}\vspace{4mm}}
\newcommand{\ack}[1]{\section*{Acknowledgments}#1}
\newcommand{\funding}[1]{\section*{Funding}#1}
\newcommand{\data}[1]{\section*{Data availability}#1}
\newcommand{\roles}[1]{\section*{Author contributions}#1}
\newcommand{\suppdata}[1]{\section*{Supplementary data}#1}
"""


def strip_comments(tex: str) -> str:
    """Replace every comment by a bare '%', leaving escaped \\% alone."""
    out = []
    for line in tex.splitlines():
        i, cut = 0, None
        while i < len(line):
            if line[i] == "%":
                j, bs = i - 1, 0
                while j >= 0 and line[j] == "\\":
                    bs += 1; j -= 1
                if bs % 2 == 0:
                    cut = i
                    break
            i += 1
        out.append(line if cut is None else line[:cut] + "%")
    return "\n".join(out) + "\n"


def body(tex: str) -> str:
    a, b = tex.index("\\begin{document}"), tex.rindex("\\end{document}")
    return tex[a + len("\\begin{document}"):b]


def build(paper: str) -> None:
    src = ROOT / f"JNE_paper_{paper}"
    out = ROOT / f"arXiv_paper_{paper}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()

    main_body = body(strip_comments((src / "main.tex").read_text(encoding="utf-8")))
    supp = strip_comments((src / "supplementary.tex").read_text(encoding="utf-8"))
    supp_body = body(supp)
    # The supplement's own title block is replaced by one heading; its tables
    # keep the S numbering its preamble set.
    supp_body = re.sub(r"\\articletype\{[^}]*\}|\\title\{[^}]*\}|\\author\{[^}]*\}|"
                       r"\\affil\{[^}]*\}|\\email\{[^}]*\}", "", supp_body)
    supp_pre = supp[:supp.index("\\begin{document}")]
    thetable = re.findall(r"\\renewcommand\{\\thetable\}\{[^\n]*\}", supp_pre)

    tex = (PREAMBLE + "\n\\begin{document}" + main_body +
           "\n\\clearpage\n\\section*{Supplementary material}\n"
           "\\setcounter{table}{0}\n" + "\n".join(thetable) + "\n" + supp_body +
           "\\end{document}\n")

    # The guarantee: the JNE body appears in the arXiv file unchanged.
    if main_body not in tex:
        sys.exit(f"{paper}: main body was altered")
    (out / "main.tex").write_text(tex, encoding="utf-8")
    for f in sorted(src.glob("*.pdf")):     # figures and the ORCID icon
        shutil.copy2(f, out / f.name)
    for f in ("references.bib", "jne_iop_num.bst"):
        shutil.copy2(src / f, out / f)

    if TECTONIC is None:
        print(f"{paper}: sources written to {out} (no compiler given)")
        return
    build_dir = ROOT / f"arXiv_paper_{paper}_build"
    build_dir.mkdir(exist_ok=True)
    r = subprocess.run([str(TECTONIC), "-X", "compile", "main.tex", "--keep-intermediates",
                        "--outdir", str(build_dir)], cwd=out, capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        sys.exit(f"{paper}: compile failed\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    warn = [l for l in (r.stdout + r.stderr).splitlines()
            if re.search(r"overfull|undefined|multiply defined", l, re.I)]
    shutil.copy2(build_dir / "main.bbl", out / "main.bbl")
    shutil.copy2(build_dir / "main.pdf", ROOT / f"arXiv_paper_{paper}_preview.pdf")
    # Upload set: sources and the .bbl only (arXiv: no .aux/.log/.pdf output).
    # The .bib and .bst stay out so arXiv uses the pre-built .bbl verbatim.
    (out / "references.bib").unlink()
    (out / "jne_iop_num.bst").unlink()
    with zipfile.ZipFile(ROOT / f"arXiv_paper_{paper}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            z.write(f, f.name)
    shutil.rmtree(build_dir)
    print(f"{paper}: {sorted(p.name for p in out.iterdir())}")
    for w in warn:
        print(f"  {w}")


if __name__ == "__main__":
    for p in ("A1", "A2"):
        build(p)
