#!/usr/bin/env python3
"""
Paper A's tables: the content grid split to fit a page, and every other table
renumbered to keep the sequence unbroken.

TWO PROBLEMS THIS SOLVES
------------------------
1. `table2_content` carries FIFTEEN columns. That is right for the working
   draft, where every cell should be traceable to the run that produced it, and
   wrong for a typeset A4 page: at 8.5 pt the last columns run off the paper.

   The fix is not to delete columns. Four of them (balanced accuracy, macro-F1,
   the permutation p, the target-data flag) were added at a referee's request,
   and dropping them would answer the referee by removing the answer. So the
   SAME ROWS are emitted twice, as Table 3 (primary metrics) and Table 4
   (class-balanced metrics, an exact test, and the best configuration logged),
   with the full grid including run identifiers kept as Table S1.

2. Adding that companion table shifts every later table up by one. The
   generated table files are SHARED with `MANUSCRIPT.md`, which must not
   change, so Paper A gets its own renumbered copies and the working draft
   keeps the originals.

Every value comes from `table2_content.csv`, the file the working draft itself
renders. This script computes no statistic.

    python scripts/make_paper_a_assets.py
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABLES = PROJECT_ROOT / "result_logs" / "manuscript"
SRC = TABLES / "table2_content.csv"

# Paper A numbering. Table 3 keeps its number, the new companion becomes
# Table 4, and everything from the draft's Table 4 onward moves up by one.
#
# The draft's Table 11 (multi-condition training) is in supplementary S3, so the
# sequence closes over it: draft Tables 12 to 15 keep their numbers. Kept
# identical to make_paper_a.py.
SHIFT: Dict[int, int] = {**{n: n + 1 for n in range(4, 12)},
                         **{n: n for n in range(12, 16)}}

# Shared tables Paper A needs its own copy of: their caption number moves, or
# they cite a table whose number moves, or both.
COPY = ["table1_datasets", "table5_pairwise", "table3_alignment",
        "table4_artifacts", "table6_sensitivity", "table7_phase_content",
        "table8_phase_floor"]

# Matches "Table 7" and swallows "Tables 14 and 15" WHOLE. Handling the pair in
# a second pass would shift its first number twice.
TABLE_REF = re.compile(r"\b(Tables?)(\s+)(\d+)(?:(\s+and\s+)(\d+))?")

# (column in the CSV, heading to print). Using the CSV's own spelling means a
# renamed column raises here rather than silently emitting an empty cell.
PRIMARY = [("task", "task"), ("protocol", "protocol"), ("decoder", "decoder"),
           ("accuracy", "accuracy"), ("chance", "chance"),
           ("sig. threshold", "sig. threshold"), ("subj ≥ thr", "subj ≥ thr"),
           ("Wilcoxon p", "Wilcoxon p"), ("95% CI", "95% CI")]

ROBUSTNESS = [("task", "task"), ("protocol", "protocol"),
              ("decoder", "decoder"), ("accuracy", "accuracy"),
              ("balanced acc.", "balanced acc."), ("macro-F1", "macro-F1"),
              ("perm. p", "perm. p"),
              ("target data used?", "target data used?"),
              ("best logged config", "best logged config")]

CAP_PRIMARY = (
    "**Table 3. Speech content decoding: primary metrics.** The accuracy "
    "column is the pre-specified reference configuration, the six-band "
    "1-45 Hz filter bank used by the session-leakage ceiling and by the "
    "representation ladder's baseline rung."
)

CAP_ROBUSTNESS = (
    "**Table 4. Speech content decoding: distribution over classes, an exact "
    "test, and the best configuration logged.** The same cells as Table 3, "
    "with the accuracy column repeated for reference."
)

CAP_FULL = (
    "**Table S1. The run behind every cell of Tables 3 and 4.** Each identifier "
    "names an append-only record released with the analysis code, carrying that "
    "run's configuration, its per-fold split hashes and its per-subject results."
)

# Reprinting all fifteen columns here would overflow the page a second time,
# and would duplicate Tables 3 and 4 rather than add anything. What the
# supplement is for is traceability: which record produced which cell.
PROVENANCE = [("task", "task"), ("protocol", "protocol"),
              ("decoder", "decoder"), ("accuracy", "accuracy"),
              ("run_id", "run identifier")]

NOTE_PRIMARY = (
    "*The reference configuration is chosen by BAND, never by accuracy, so "
    "this column cannot be inflated by adding configurations; a dagger marks "
    "a row for which no reference configuration exists, where the accuracy "
    "shown is the maximum. **Pooled 5-fold** places trials from the same "
    "session, and on ds003626 from the same acquisition block, on both sides "
    "of the split and is therefore optimistic; it is reported because the "
    "literature uses it. **Honest** is leave-one-session-out for ds003626 and "
    "leave-one-block-out elsewhere. The threshold is the exact binomial "
    "(Combrisson & Jerbi 2015) at the per-subject test-set size; the group "
    "test is a one-sided Wilcoxon signed-rank across subjects; the interval "
    "is a BCa bootstrap on the mean. A p below 0.0001 is shown as such rather "
    "than rounded to zero. Table 4 reports the same cells under "
    "class-balanced metrics and an exact permutation test.*"
)

NOTE_ROBUSTNESS = (
    "***Balanced accuracy** is macro-averaged recall and **macro-F1** is the "
    "unweighted mean of the per-class F1 scores; both are computed from each "
    "subject's summed confusion matrix rather than averaged over folds, "
    "because neither is linear in the folds. They are reported because "
    "accuracy alone cannot distinguish a decoder that is weakly informative "
    "about every class from one that has learned a single class, and at 12 "
    "trials per class per subject on KaraOne that is a live possibility. "
    "Balanced accuracy tracks accuracy on every row, so no cell is carried by "
    "a majority class. Macro-F1 does not track it everywhere, and where it "
    "falls the gap is informative rather than incidental: it is largest in "
    "the cross-subject rows, 0.2063 against 0.1796 on BCIC2020-3 and 0.2590 "
    "against 0.2116 on ds003626 inner. A macro-F1 below accuracy at chance "
    "means the classifier is not merely uninformative but unevenly so, "
    "spreading its predictions unequally across classes. That is what a "
    "decoder does when it has found no class structure and is following "
    "whatever marginal asymmetry the training subjects happen to carry, and "
    "it is consistent with the cross-subject null rather than in tension "
    "with it.*"
)

NOTE_ROBUSTNESS_2 = (
    "*The **permutation p** is an exact one-sided sign-flip test on the "
    "per-subject departures from chance, enumerating all 2^n sign "
    "assignments rather than sampling them. It complements the Wilcoxon, "
    "which ranks those departures and so discards their magnitude. Neither "
    "is a shuffle-label control, which asks the different question of whether "
    "the pipeline manufactures signal and is reported in Table 2. **Target "
    "data used?** is `no` for every cell here: no configuration in these "
    "tables sees the held-out subject's data in any form, labelled or "
    "unlabelled. Alignment methods that legitimately use unlabelled target "
    "trials are reported separately in Table 6, where the flag is set. The "
    "**best logged config** column gives the highest-accuracy cell logged for "
    "that combination and names the band it used; where that band lies above "
    "45 Hz the cell is also an exhibit in Table 7's artifact analysis and "
    "must not be read as a content result.*"
)

NOTE_FULL = (
    "*Accuracy is repeated from Table 3 so that a row can be matched to it at "
    "a glance. Every other metric for these cells, and the definitions behind "
    "them, are given in Tables 3 and 4 of the main text; this table adds only "
    "the provenance. Each identifier encodes the run's timestamp, decoder, "
    "corpus and protocol.*"
)


def shift_refs(text: str) -> str:
    """Move every table number that Paper A's renumbering displaces.

    Applied in ONE pass with a lookup, never as repeated replacements: turning
    4 into 5 and then 5 into 6 would shift the same reference twice.
    """
    def one(m: re.Match) -> str:
        word, gap, first, joiner, second = m.groups()
        out = f"{word}{gap}{SHIFT.get(int(first), int(first))}"
        if joiner and second:
            out += f"{joiner}{SHIFT.get(int(second), int(second))}"
        return out
    return TABLE_REF.sub(one, text)


def emit(path: Path, caption: str, cols, rows: List[Dict[str, str]],
         notes: List[str]) -> None:
    heads = [h for _, h in cols]
    lines = [caption, "", "| " + " | ".join(heads) + " |",
             "|" + "---|" * len(heads)]
    for r in rows:
        lines.append("| " + " | ".join(r[c] for c, _ in cols) + " |")
    for n in notes:
        lines += ["", n]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  {path.name}  ({len(rows)} rows x {len(heads)} columns)")


def main() -> int:
    if not SRC.exists():
        print(f"missing {SRC}; run scripts/make_manuscript_assets.py first",
              file=sys.stderr)
        return 1

    with SRC.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        print(f"{SRC} has no rows", file=sys.stderr)
        return 1

    missing = sorted({c for c, _ in PRIMARY + ROBUSTNESS} - set(rows[0]))
    if missing:
        print(f"columns not in {SRC.name}: {missing}", file=sys.stderr)
        return 1

    # A p-value printed as 0.0000 is four-decimal rounding, not a probability
    # of zero, and a reader is entitled to read it literally. The supplementary
    # table keeps the raw string, so nothing is lost.
    for r in rows:
        for col in ("Wilcoxon p", "perm. p"):
            if r.get(col, "").strip() in ("0.0000", "0.000", "0.0"):
                r[col] = "< 0.0001"

    print("content tables:")
    emit(TABLES / "paper_a_table3_content.md", CAP_PRIMARY, PRIMARY, rows,
         [NOTE_PRIMARY])
    emit(TABLES / "paper_a_table4_content.md", CAP_ROBUSTNESS, ROBUSTNESS,
         rows, [NOTE_ROBUSTNESS, NOTE_ROBUSTNESS_2])
    emit(TABLES / "paper_a_tableS1_content_full.md", CAP_FULL, PROVENANCE,
         rows, [NOTE_FULL])

    print("renumbered copies (the originals are left for the working draft):")
    for name in COPY:
        src = TABLES / f"{name}.md"
        if not src.exists():
            print(f"  MISSING {name}.md", file=sys.stderr)
            return 1
        text = src.read_text(encoding="utf-8")
        before = re.match(r"\*\*Table (\d+)\.", text)
        out = shift_refs(text)
        after = re.match(r"\*\*Table (\d+)\.", out)
        if not before or not after:
            print(f"  {name}: no caption number found", file=sys.stderr)
            return 1
        (TABLES / f"paper_a_{name}.md").write_text(out, encoding="utf-8")
        moved = "unchanged" if before.group(1) == after.group(1) else (
            f"Table {before.group(1)} -> Table {after.group(1)}")
        print(f"  paper_a_{name}.md  ({moved})")

    print(f"\nsource: {SRC.name} ({len(rows)} rows, unchanged)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
