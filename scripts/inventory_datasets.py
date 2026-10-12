#!/usr/bin/env python3
"""
Dataset inventory — reads only metadata (no EEG loading).
Prints a comprehensive summary to the terminal AND saves a Word document.

Output file: figures/cross-dataset overview.docx  (Word 2007+ format)

Run:
    cd eeg_speech
    python scripts/inventory_datasets.py
"""

import io
import pickle
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))   # so `src.` imports resolve when run directly
DATA_ROOT    = PROJECT_ROOT / "data"
OUT_PATH     = PROJECT_ROOT / "figures" / "cross-dataset overview.docx"


# ─────────────────────────────────────────────────────────────────────────────
# Dual-writer: every print() goes to both terminal and a string buffer
# ─────────────────────────────────────────────────────────────────────────────

class _Tee:
    def __init__(self, *streams):
        self._streams = streams
    def write(self, data):
        for s in self._streams:
            s.write(data)
    def flush(self):
        for s in self._streams:
            s.flush()

_buf = io.StringIO()
sys.stdout = _Tee(sys.__stdout__, _buf)


# ─────────────────────────────────────────────────────────────────────────────
# Word document helpers
# ─────────────────────────────────────────────────────────────────────────────

def _set_cell_bg(cell, hex_color):
    """Set table cell background colour (e.g. 'D9E1F2')."""
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd  = OxmlElement("w:shd")
    shd.set(qn("w:val"),   "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"),  hex_color)
    tcPr.append(shd)


def _add_word_table(doc, headers, rows, col_widths_inches=None):
    """Add a formatted table to the Word document."""
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"

    # header row
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        hdr_cells[i].paragraphs[0].runs[0].bold = True
        hdr_cells[i].paragraphs[0].runs[0].font.size = Pt(10)
        _set_cell_bg(hdr_cells[i], "1F4E79")
        hdr_cells[i].paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # data rows
    for ri, row in enumerate(rows):
        cells = table.rows[ri + 1].cells
        bg    = "D9E1F2" if ri % 2 == 0 else "FFFFFF"
        for ci, val in enumerate(row):
            cells[ci].text = str(val)
            cells[ci].paragraphs[0].runs[0].font.size = Pt(9)
            _set_cell_bg(cells[ci], bg)

    # column widths
    if col_widths_inches:
        for i, w in enumerate(col_widths_inches):
            for row in table.rows:
                row.cells[i].width = Inches(w)

    return table


def _add_heading(doc, text, level=1):
    p = doc.add_heading(text, level=level)
    for run in p.runs:
        run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
    return p


# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────

def hr(char="─", width=72):
    print(char * width)

def section(title):
    hr("═")
    print(f"  {title}")
    hr("═")

def subsection(title):
    hr("─")
    print(f"  {title}")
    hr("─")

def fmt_table(rows, headers, col_widths=None):
    if col_widths is None:
        col_widths = [max(len(str(r[i])) for r in ([headers] + rows))
                      for i in range(len(headers))]
    fmt = "  " + "  ".join(f"{{:<{w}}}" for w in col_widths)
    print(fmt.format(*headers))
    print("  " + "  ".join("─" * w for w in col_widths))
    for row in rows:
        print(fmt.format(*[str(x) for x in row]))


# ─────────────────────────────────────────────────────────────────────────────
# DATASET 1 — Inner Speech (OpenNeuro ds003626)
# ─────────────────────────────────────────────────────────────────────────────

INNER_CLASSES   = {31: "up", 32: "down", 33: "right", 34: "left"}
# CORRECTED 2026-07-30 (S0-PRE-A): 0 and 1 were transposed. See
# docs/S0_PRE_A_VERDICT.md. Do not "fix" this back to 0=inner.
INNER_CONDS     = {0: "pronounced", 1: "inner", 2: "visualized"}

def inventory_inner_speech(root: Path):
    section("DATASET 1 — Inner Speech  (OpenNeuro ds003626 / Nieto et al. 2022)")

    deriv_root = root / "derivatives"
    subjects   = sorted(p.name.replace("sub-", "")
                         for p in root.iterdir()
                         if p.is_dir() and p.name.startswith("sub-"))

    print(f"\n  Location : {root}")
    print(f"  Subjects : {len(subjects)}  ({', '.join('sub-'+s for s in subjects)})")
    print(f"  Paradigm : Inner Speech · Pronounced Speech · Visualized Condition")
    print(f"  Classes  : 4 words — Up / Down / Right / Left")
    print(f"  Channels : 136 EEG + exG  (BioSemi ActiveTwo, 1024 Hz raw)")
    print(f"  Epoch win: –200 ms … 800 ms (stimulus onset = t=0)")

    # ── per-subject / per-session breakdown ──────────────────────────────────
    print()
    subsection("Per-subject trial counts (from derivatives events.dat)")

    rows      = []
    totals    = Counter()
    usable    = []   # subjects with ≥20 inner-speech trials in at least 1 session

    for sub in subjects:
        sub_totals = Counter()
        sessions   = sorted(
            p.name.replace("ses-", "")
            for p in (root / f"sub-{sub}").iterdir()
            if p.is_dir() and p.name.startswith("ses-")
        )
        for ses in sessions:
            p = deriv_root / f"sub-{sub}" / f"ses-{ses}" / \
                f"sub-{sub}_ses-{ses}_events.dat"
            if not p.exists():
                continue
            with open(p, "rb") as fh:
                ev = np.array(pickle.load(fh))
            for cond in [0, 1, 2]:
                n = int((ev[:, 2] == cond).sum())
                sub_totals[cond] += n
                totals[cond]     += n

        # condition code 0 = PRONOUNCED, 1 = INNER (S0-PRE-A correction)
        pronounced_n = sub_totals[0]
        inner_n      = sub_totals[1]
        visual_n     = sub_totals[2]
        total_n      = inner_n + pronounced_n + visual_n
        if inner_n >= 20:
            usable.append(sub)
        rows.append([f"sub-{sub}", pronounced_n, inner_n, visual_n, total_n])

    fmt_table(rows,
              ["Subject", "Pronounced", "Inner", "Visualized", "Total"],
              [10, 11, 7, 11, 7])

    hr()
    print(f"  TOTAL trials  :  pronounced={totals[0]}  inner={totals[1]}  "
          f"visualized={totals[2]}  all={sum(totals.values())}")
    print(f"  Usable subs   :  {len(usable)}/{len(subjects)}  (≥20 inner-speech trials)")
    print(f"  Usable IDs    :  {', '.join('sub-'+s for s in usable)}")

    # ── class balance ─────────────────────────────────────────────────────────
    print()
    subsection("Class balance — inner speech trials across all usable subjects")

    class_counts = Counter()
    for sub in usable:
        sessions = sorted(
            p.name.replace("ses-", "")
            for p in (root / f"sub-{sub}").iterdir()
            if p.is_dir() and p.name.startswith("ses-")
        )
        for ses in sessions:
            p = deriv_root / f"sub-{sub}" / f"ses-{ses}" / \
                f"sub-{sub}_ses-{ses}_events.dat"
            if not p.exists():
                continue
            with open(p, "rb") as fh:
                ev = np.array(pickle.load(fh))
            # ds003626 v2.1.2 codes classes 0-3 where v1.0.0 used 1-4. Without
            # normalising, every count below silently loses one class and reports
            # 75% of the trials. See docs/DATASETS.md §1.2.
            from src.dataio.inner_speech_derivatives_loader import (
                normalize_class_codes)
            cls = normalize_class_codes(ev[:, 1])
            inner_mask = ev[:, 2] == 1   # code 1 = INNER (S0-PRE-A correction)
            for cls_idx in [1, 2, 3, 4]:
                n = int(((cls == cls_idx) & inner_mask).sum())
                class_counts[cls_idx] += n

    rows2 = []
    total_cls = sum(class_counts.values())
    for code, name in [(1, "up"), (2, "down"), (3, "right"), (4, "left")]:
        n = class_counts[code]
        rows2.append([f"  {name}", f"code {30+code}", n, f"{100*n/max(total_cls,1):.1f}%"])
    fmt_table(rows2, ["Class", "BDF code", "Trials", "Share"], [10, 9, 8, 7])
    print(f"\n  Chance level : {100/4:.1f}%  (4-class uniform)")


# ─────────────────────────────────────────────────────────────────────────────
# DATASET 2 — KaraOne
# ─────────────────────────────────────────────────────────────────────────────

def _find_karaone_data_dir(subj_root: Path) -> Path | None:
    """Drill past the nested p/spoclab/... path to the actual data dir."""
    for p in subj_root.rglob("epoch_inds.mat"):
        return p.parent
    return None


def _read_karaone_labels(data_dir: Path, subject: str):
    """
    Read imagined and pronounced label files.
    Returns (imagined_labels, pronounced_labels) as lists of strings.
    Phoneme labels are wrapped in //, word labels are plain text.
    """
    def _read(path):
        if not path.exists():
            return []
        lines = [ln.strip() for ln in path.read_text(errors="ignore").splitlines()
                 if ln.strip()]
        # kinect label files have 2-column phoneme lines like "/uw/ ooh"
        # and single-word lines like "gnaw". Normalise.
        out = []
        for ln in lines:
            parts = ln.split()
            if parts and parts[0].startswith("/") and parts[0].endswith("/"):
                out.append(parts[0])           # keep "/uw/" form
            elif len(parts) == 1:
                out.append(parts[0])           # plain word
        return out

    kin_dir  = data_dir / "kinect_data"
    imagined = _read(kin_dir / f"{subject}.txt")
    pronounc = _read(kin_dir / f"{subject}_p.txt")
    return imagined, pronounc


def inventory_karaone(root: Path):
    section("DATASET 2 — KaraOne  (Zhao et al. 2015)")

    subjects = sorted(
        p.name for p in root.iterdir()
        if p.is_dir() and not p.name.startswith(".")
        and p.name not in ("__MACOSX",)
    )

    print(f"\n  Location  : {root}")
    print(f"  Subjects  : {len(subjects)}  ({', '.join(subjects)})")
    print(f"  Paradigm  : Imagined Speech + Pronounced (Overt) Speech")
    print(f"  Paradigm A: Phoneme-level  — /uw/ /tiy/ /iy/ /m/ /n/ /piy/ /diy/")
    print(f"  Paradigm B: Word-level     — gnaw / knew / pat / pot")
    print(f"  Format    : Neuroscan .cnt  (64 EEG channels, 1000 Hz)")
    print(f"  Extras    : Kinect face-capture (.3D, .AnimU, .wav) per trial")

    # ── per-subject breakdown ─────────────────────────────────────────────────
    print()
    subsection("Per-subject trial counts (from kinect label files)")

    all_phonemes = set()
    all_words    = set()
    rows         = []
    totals       = defaultdict(int)
    usable       = []

    for sub in subjects:
        subj_root = root / sub
        data_dir  = _find_karaone_data_dir(subj_root)
        if data_dir is None:
            rows.append([sub, "—", "—", "—", "—", "—", "—", "NO DATA"])
            continue

        imagined, pronounced = _read_karaone_labels(data_dir, sub)

        # split into phoneme vs word trials
        im_ph  = [l for l in imagined  if l.startswith("/")]
        im_wd  = [l for l in imagined  if not l.startswith("/")]
        pr_ph  = [l for l in pronounced if l.startswith("/")]
        pr_wd  = [l for l in pronounced if not l.startswith("/")]

        all_phonemes.update(im_ph); all_phonemes.update(pr_ph)
        all_words.update(im_wd);    all_words.update(pr_wd)

        total = len(imagined) + len(pronounced)
        totals["im_ph"] += len(im_ph); totals["im_wd"] += len(im_wd)
        totals["pr_ph"] += len(pr_ph); totals["pr_wd"] += len(pr_wd)

        cnt_files = list(data_dir.glob("*.cnt"))
        has_cnt   = f"✓ {cnt_files[0].name}" if cnt_files else "✗ (no .cnt)"
        if total > 0:
            usable.append(sub)
        rows.append([sub, len(im_ph), len(im_wd), len(pr_ph), len(pr_wd),
                     len(imagined)+len(pronounced), has_cnt])

    fmt_table(rows,
              ["Subject", "Im.Phone", "Im.Word", "Pr.Phone", "Pr.Word", "Total", ".cnt"],
              [9, 9, 8, 9, 8, 7, 13])

    hr()
    print(f"  TOTAL trials  :  imag-phoneme={totals['im_ph']}  imag-word={totals['im_wd']}  "
          f"pron-phoneme={totals['pr_ph']}  pron-word={totals['pr_wd']}")
    total_all = sum(totals.values())
    print(f"  Grand total   :  {total_all} trials across {len(usable)} subjects")

    # ── label vocabulary ───────────────────────────────────────────────────────
    print()
    subsection("Label vocabulary")

    ph_sorted = sorted(all_phonemes)
    wd_sorted = sorted(all_words)
    print(f"  Phonemes ({len(ph_sorted)}) : {', '.join(ph_sorted)}")
    print(f"  Words    ({len(wd_sorted)}) : {', '.join(wd_sorted)}")

    # ── class balance across all subjects ─────────────────────────────────────
    print()
    subsection("Imagined speech class balance across all subjects")

    label_counts = Counter()
    for sub in subjects:
        subj_root = root / sub
        data_dir  = _find_karaone_data_dir(subj_root)
        if data_dir is None:
            continue
        imagined, _ = _read_karaone_labels(data_dir, sub)
        label_counts.update(imagined)

    total_im = sum(label_counts.values())
    rows3 = []
    for lbl in sorted(label_counts, key=lambda x: (not x.startswith("/"), x)):
        n    = label_counts[lbl]
        kind = "phoneme" if lbl.startswith("/") else "word"
        rows3.append([lbl, kind, n, f"{100*n/max(total_im,1):.1f}%"])
    fmt_table(rows3, ["Label", "Type", "Trials", "Share"], [10, 8, 7, 7])

    print(f"\n  Chance (phoneme, 7-class) : {100/7:.1f}%")
    print(f"  Chance (word,    4-class) : {100/4:.1f}%")
    print(f"  Chance (all labels,    {len(label_counts)}-class) : {100/max(len(label_counts),1):.1f}%")


# ─────────────────────────────────────────────────────────────────────────────
# CROSS-DATASET summary
# ─────────────────────────────────────────────────────────────────────────────

def cross_dataset_summary():
    section("CROSS-DATASET OVERVIEW")
    rows = [
        ["Inner Speech",  "ds003626",  "10", "3",   "136", "1024", "4",  "inner/pron/visual",     "BIDS .bdf"],
        ["KaraOne",       "Zhao 2015", "14", "1",   "64",  "1000", "11", "imagined+pronounced",   ".cnt/.set"],
    ]
    fmt_table(rows,
              ["Dataset", "Reference", "Subs", "Sess", "Chans", "Hz", "Classes", "Paradigm", "Format"],
              [13, 10, 5, 5, 6, 5, 8, 22, 10])

    print()
    hr()
    print("""
  Label harmonization note
  ─────────────────────────
  Inner Speech  → 4 direction words: up / down / right / left
  KaraOne words → 4 English words  : gnaw / knew / pat / pot

  These are DIFFERENT vocabularies. For cross-dataset transfer the options are:
    (A) Train separately, transfer features (domain adaptation) — most common
    (B) Map to shared phoneme space (up→/ʌp/, gnaw→/nɔ/, etc.) — complex
    (C) Binary: inner vs. pronounced  — paradigm-level classification

  Recommended: Option (A) — train on inner_speech, fine-tune/adapt on KaraOne.
  This matches the abstract: "train-A/test-B cross-dataset transfer."
""")


# ─────────────────────────────────────────────────────────────────────────────
# Word document builder
# ─────────────────────────────────────────────────────────────────────────────

def _save_word_doc(inner_root: Path, karaone_root: Path) -> None:
    """
    Build a formatted Word document from dataset metadata.
    Reads the same pickle / text files as the print functions — no EEG loading.
    """
    doc = Document()

    # page margins
    for sec in doc.sections:
        sec.top_margin    = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin   = Inches(1.2)
        sec.right_margin  = Inches(1.2)

    # ── title ──────────────────────────────────────────────────────────────
    title = doc.add_heading("EEG Speech Decoding — Dataset Inventory", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in title.runs:
        run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)

    sub = doc.add_paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d  %H:%M')}")
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph()

    # ── section 1: cross-dataset overview ──────────────────────────────────
    _add_heading(doc, "1.  Cross-Dataset Overview", 1)
    _add_word_table(
        doc,
        ["Dataset", "Reference", "Subs", "Sess", "Chans", "Hz", "Classes", "Paradigm", "Format"],
        [
            ["Inner Speech",  "ds003626",  "10", "3", "136", "1024", "4",  "inner / pron / visual",  "BIDS .bdf"],
            ["KaraOne",       "Zhao 2015", "14", "1", "64",  "1000", "11", "imagined + pronounced",  ".cnt / .set"],
        ],
        col_widths_inches=[1.4, 1.0, 0.55, 0.55, 0.65, 0.55, 0.75, 1.55, 1.0],
    )

    doc.add_paragraph()
    p = doc.add_paragraph(); p.add_run("Label harmonization note").bold = True
    doc.add_paragraph(
        "Inner Speech uses 4 direction words (up / down / right / left); "
        "KaraOne uses 4 English words (gnaw / knew / pat / pot) plus 7 phoneme classes. "
        "These vocabularies do NOT overlap.  For cross-dataset transfer the recommended "
        "approach is Option A — train on Inner Speech, fine-tune / domain-adapt on KaraOne "
        "(matching the abstract's train-A / test-B design)."
    )

    # ── section 2: inner speech ─────────────────────────────────────────────
    _add_heading(doc, "2.  Inner Speech Dataset  (OpenNeuro ds003626 / Nieto et al. 2022)", 1)

    doc.add_paragraph(
        f"Location: {inner_root}\n"
        "Paradigm: Inner Speech · Pronounced Speech · Visualized Condition\n"
        "Classes : 4 words — Up / Down / Right / Left  (BDF codes 31–34)\n"
        "Channels: 136 EEG + exG  (BioSemi ActiveTwo, 1 024 Hz raw)\n"
        "Epoch   : −200 ms … +800 ms relative to stimulus onset"
    )

    # per-subject trial counts
    _add_heading(doc, "Per-subject trial counts  (from derivatives events.dat)", 2)

    deriv_root = inner_root / "derivatives"
    subjects   = sorted(p.name.replace("sub-", "")
                        for p in inner_root.iterdir()
                        if p.is_dir() and p.name.startswith("sub-"))

    is_rows   = []
    is_totals = Counter()
    is_usable = []

    for sub_id in subjects:
        sub_totals = Counter()
        sessions   = sorted(
            p.name.replace("ses-", "")
            for p in (inner_root / f"sub-{sub_id}").iterdir()
            if p.is_dir() and p.name.startswith("ses-")
        )
        for ses in sessions:
            dat = deriv_root / f"sub-{sub_id}" / f"ses-{ses}" / \
                  f"sub-{sub_id}_ses-{ses}_events.dat"
            if not dat.exists():
                continue
            with open(dat, "rb") as fh:
                ev = np.array(pickle.load(fh))
            for cond in [0, 1, 2]:
                n = int((ev[:, 2] == cond).sum())
                sub_totals[cond] += n
                is_totals[cond]  += n
        # condition code 0 = PRONOUNCED, 1 = INNER (S0-PRE-A correction)
        pronounced_n = sub_totals[0]
        inner_n      = sub_totals[1]
        visual_n     = sub_totals[2]
        total_n      = inner_n + pronounced_n + visual_n
        if inner_n >= 20:
            is_usable.append(sub_id)
        is_rows.append([f"sub-{sub_id}", str(pronounced_n), str(inner_n),
                        str(visual_n), str(total_n)])

    _add_word_table(
        doc,
        ["Subject", "Pronounced", "Inner", "Visualized", "Total"],
        is_rows,
        col_widths_inches=[1.2, 1.2, 1.0, 1.2, 0.9],
    )

    doc.add_paragraph(
        f"Total trials :  pronounced = {is_totals[0]}  |  inner = {is_totals[1]}  "
        f"|  visualized = {is_totals[2]}  |  all = {sum(is_totals.values())}\n"
        f"Usable subjects (≥ 20 inner-speech trials): "
        f"{len(is_usable)} / {len(subjects)}  "
        f"({', '.join('sub-'+s for s in is_usable)})"
    )

    # class balance — inner speech
    _add_heading(doc, "Class balance — inner speech trials (usable subjects only)", 2)

    class_counts = Counter()
    for sub_id in is_usable:
        sessions = sorted(
            p.name.replace("ses-", "")
            for p in (inner_root / f"sub-{sub_id}").iterdir()
            if p.is_dir() and p.name.startswith("ses-")
        )
        for ses in sessions:
            dat = deriv_root / f"sub-{sub_id}" / f"ses-{ses}" / \
                  f"sub-{sub_id}_ses-{ses}_events.dat"
            if not dat.exists():
                continue
            with open(dat, "rb") as fh:
                ev = np.array(pickle.load(fh))
            # See the note at the other class-count site: v2.1.2 codes 0-3.
            from src.dataio.inner_speech_derivatives_loader import (
                normalize_class_codes)
            cls = normalize_class_codes(ev[:, 1])
            inner_mask = ev[:, 2] == 1   # code 1 = INNER (S0-PRE-A correction)
            for cls_idx in [1, 2, 3, 4]:
                n = int(((cls == cls_idx) & inner_mask).sum())
                class_counts[cls_idx] += n

    total_cls = sum(class_counts.values())
    cb_rows = []
    for code, name in [(1, "up"), (2, "down"), (3, "right"), (4, "left")]:
        n = class_counts[code]
        cb_rows.append([name, f"code {30+code}", str(n),
                        f"{100*n/max(total_cls,1):.1f}%"])

    _add_word_table(
        doc,
        ["Class", "BDF code", "Trials", "Share"],
        cb_rows,
        col_widths_inches=[1.2, 1.1, 1.0, 0.9],
    )
    doc.add_paragraph(f"Chance level: {100/4:.1f}%  (4-class uniform)")

    # ── section 3: KaraOne ─────────────────────────────────────────────────
    _add_heading(doc, "3.  KaraOne Dataset  (Zhao et al. 2015)", 1)

    ka_root  = karaone_root
    subjects_ka = sorted(
        p.name for p in ka_root.iterdir()
        if p.is_dir() and not p.name.startswith(".")
        and p.name not in ("__MACOSX",)
    )

    doc.add_paragraph(
        f"Location : {ka_root}\n"
        f"Subjects : {len(subjects_ka)}  ({', '.join(subjects_ka)})\n"
        "Paradigm A: phoneme-level  — /uw/ /tiy/ /iy/ /m/ /n/ /piy/ /diy/\n"
        "Paradigm B: word-level     — gnaw / knew / pat / pot\n"
        "Format   : Neuroscan .cnt  (64 EEG channels, 1 000 Hz)"
    )

    # per-subject trial counts
    _add_heading(doc, "Per-subject trial counts  (from kinect label files)", 2)

    ka_rows   = []
    ka_totals = defaultdict(int)
    ka_usable = []
    all_phonemes: set = set()
    all_words:    set = set()
    label_counts: Counter = Counter()

    for sub_id in subjects_ka:
        data_dir = _find_karaone_data_dir(ka_root / sub_id)
        if data_dir is None:
            ka_rows.append([sub_id, "—", "—", "—", "—", "—", "NO DATA"])
            continue

        imagined, pronounced = _read_karaone_labels(data_dir, sub_id)
        im_ph = [l for l in imagined   if l.startswith("/")]
        im_wd = [l for l in imagined   if not l.startswith("/")]
        pr_ph = [l for l in pronounced if l.startswith("/")]
        pr_wd = [l for l in pronounced if not l.startswith("/")]

        all_phonemes.update(im_ph); all_phonemes.update(pr_ph)
        all_words.update(im_wd);    all_words.update(pr_wd)
        label_counts.update(imagined)

        ka_totals["im_ph"] += len(im_ph); ka_totals["im_wd"] += len(im_wd)
        ka_totals["pr_ph"] += len(pr_ph); ka_totals["pr_wd"] += len(pr_wd)

        cnt_files = list(data_dir.glob("*.cnt"))
        has_cnt   = f"✓ {cnt_files[0].name}" if cnt_files else "✗"
        if len(imagined) + len(pronounced) > 0:
            ka_usable.append(sub_id)
        ka_rows.append([sub_id, str(len(im_ph)), str(len(im_wd)),
                        str(len(pr_ph)), str(len(pr_wd)),
                        str(len(imagined)+len(pronounced)), has_cnt])

    _add_word_table(
        doc,
        ["Subject", "Im.Phone", "Im.Word", "Pr.Phone", "Pr.Word", "Total", ".cnt"],
        ka_rows,
        col_widths_inches=[1.0, 0.9, 0.9, 0.9, 0.9, 0.7, 2.0],
    )

    total_ka = sum(ka_totals.values())
    doc.add_paragraph(
        f"Total trials :  imagined-phoneme = {ka_totals['im_ph']}  |  "
        f"imagined-word = {ka_totals['im_wd']}  |  "
        f"pronounced-phoneme = {ka_totals['pr_ph']}  |  "
        f"pronounced-word = {ka_totals['pr_wd']}\n"
        f"Grand total  :  {total_ka} trials across {len(ka_usable)} subjects"
    )

    # label vocabulary
    _add_heading(doc, "Label vocabulary", 2)
    ph_sorted = sorted(all_phonemes)
    wd_sorted = sorted(all_words)
    doc.add_paragraph(
        f"Phonemes ({len(ph_sorted)}): {', '.join(ph_sorted)}\n"
        f"Words    ({len(wd_sorted)}): {', '.join(wd_sorted)}"
    )

    # imagined speech class balance
    _add_heading(doc, "Imagined speech class balance (all subjects)", 2)

    total_im = sum(label_counts.values())
    im_cb_rows = []
    for lbl in sorted(label_counts, key=lambda x: (not x.startswith("/"), x)):
        n    = label_counts[lbl]
        kind = "phoneme" if lbl.startswith("/") else "word"
        im_cb_rows.append([lbl, kind, str(n),
                           f"{100*n/max(total_im,1):.1f}%"])

    _add_word_table(
        doc,
        ["Label", "Type", "Trials", "Share"],
        im_cb_rows,
        col_widths_inches=[1.4, 1.0, 1.0, 0.9],
    )
    doc.add_paragraph(
        f"Chance (phoneme, 7-class): {100/7:.1f}%\n"
        f"Chance (word,    4-class): {100/4:.1f}%\n"
        f"Chance (all {len(label_counts)} labels):   "
        f"{100/max(len(label_counts),1):.1f}%"
    )

    # ── save ───────────────────────────────────────────────────────────────
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_PATH)
    print(f"\n  Word document saved → {OUT_PATH}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    inner_root   = DATA_ROOT / "raw" / "inner_speech"
    karaone_root = DATA_ROOT / "raw" / "karaone"

    print()
    cross_dataset_summary()
    print()
    inventory_inner_speech(inner_root)
    print()
    inventory_karaone(karaone_root)
    print()
    hr("═")
    print("  Inventory complete.")
    hr("═")

    # ── build Word document ──────────────────────────────────────────────────
    print("\n  Building Word document …", flush=True)
    _save_word_doc(inner_root, karaone_root)
    hr("═")
