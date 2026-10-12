#!/usr/bin/env python3
"""
Seed docs/PAPER_A.md: the submission version of the manuscript.

WHAT THIS IS FOR
----------------
`docs/MANUSCRIPT.md` is the author's working draft and MUST NOT CHANGE. Paper A
is the document that goes to a journal. It carries the same science and drops
everything that exists only because the draft lives in a repository:

  * the provenance note telling a future session to regenerate rather than edit
  * four references to source files (two reports, two scripts)
  * the figure list's file paths, which a reader cannot open and a typesetter
    does not want
  * the section symbol, 45 of them, replaced by the word "Section" so the
    cross-references read as prose

It also repoints the content table at Paper A's page-width version (see
make_paper_a_assets.py) and adds the front matter a submission needs.

RUN ONCE. Paper A is edited by hand after this: the abstract is cut to 245
words, prose is consolidated, tables renumbered. Re-running would discard that
work, so this script REFUSES to overwrite an existing file unless --force is
given, and it never writes to MANUSCRIPT.md.

    python scripts/make_paper_a.py
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC = PROJECT_ROOT / "docs" / "MANUSCRIPT.md"
OUT = PROJECT_ROOT / "docs" / "PAPER_A.md"
OUT_SUPP = PROJECT_ROOT / "docs" / "PAPER_A_SUPPLEMENT.md"

# IOP hosts supplementary material as separate files, so the supplement is its
# own document with its own front page, not an appendix to the article.
SUPP_TITLE_PAGE = """\
# Supplementary material

**How large an effect would we have seen? Bounded cross-subject nulls for imagined-speech decoding across three EEG corpora**
Blessing Isoyiza Adeika, Onyema Osuagwu, Morgan State University
"""

TITLE_PAGE = """\
# How large an effect would we have seen? Bounded cross-subject nulls for imagined-speech decoding across three EEG corpora

**Blessing Isoyiza Adeika, Onyema Osuagwu**
Morgan State University, Baltimore, Maryland, United States

**Correspondence:** Blessing Isoyiza Adeika (blade3@morgan.edu)

**Keywords:** imagined speech, brain-computer interface, electroencephalography, cross-subject generalisation, electromyographic artifact, negative results
"""

# Paper A splits the 15-column content table into Tables 3 and 4, so every
# later table moves up by one. Kept in step with make_paper_a_assets.py, which
# applies the same map to the tables themselves.
# The draft's Table 11 (multi-condition training) moved to supplementary S3, so
# the sequence closes over it: draft Tables 4 to 11 move up by one for the split
# content table, and draft Tables 12 to 15 keep their numbers. Kept identical to
# make_paper_a_assets.py.
SHIFT = {**{n: n + 1 for n in range(4, 12)}, **{n: n for n in range(12, 16)}}

# Tables whose generated file is shared with the working draft. Paper A renders
# its own renumbered copy of each, leaving the original untouched.
COPIED_TABLES = ["table1_datasets", "table5_pairwise", "table3_alignment",
                 "table4_artifacts", "table6_sensitivity",
                 "table7_phase_content", "table8_phase_floor"]

# Matches "Table 7" and swallows "Tables 14 and 15" WHOLE. Handling the pair in
# a second pass would shift its first number twice, which is exactly the defect
# this pattern exists to prevent.
TABLE_REF = re.compile(r"\b(Tables?)(\s+)(\d+)(?:(\s+and\s+)(\d+))?")

# The methodology diagram becomes Figure 1, so the nine existing figures each
# move up by one. Same one-pass treatment as the tables, pair form included.
FIG_SHIFT = {n: n + 1 for n in range(1, 10)}
FIGURE_REF = re.compile(r"\b(Figures?)(\s+)(\d+)(?:(\s+and\s+)(\d+))?")

# Each replacement must match exactly once. A silent miss would leave a
# repository path in a submitted paper, so a miss is a hard error.
EXACT: List[Tuple[str, str, str]] = [
    ("provenance note",
     """**Provenance:** Every number is generated from
`result_logs/` by `scripts/make_manuscript_assets.py`; tables are in
`result_logs/manuscript/`. Regenerate rather than edit.

""",
     ""),

    ("benchmark comparison file",
     """like-for-like independent re-analysis exists we match or exceed it
(`result_logs/benchmark_comparison.md`).""",
     """like-for-like independent re-analysis exists we match or exceed it."""),

    ("verification script",
     """exception is recorded as a failure rather than allowed to pass silently
(`scripts/verify_breakthrough.py`).""",
     """exception is recorded as a failure rather than allowed to pass
silently."""),

    ("session-leakage report file",
     """session leakage.** Full numbers in `result_logs/s5_session_leakage.md`.""",
     """session leakage.** Per-corpus figures are given in the supplementary
material."""),

    # The working draft's abstract runs to 317 words. Journals cap abstracts,
    # and the cut is editorial rather than mechanical, so the replacement text
    # lives here: re-seeding reproduces it instead of silently restoring the
    # long version. Exactly 245 words, asserted after substitution.
    ("abstract, cut to 245 words",
     """Imagined-speech brain-computer interfaces are built for people who cannot
speak, and the scalp-EEG literature reports subject-dependent accuracies of 80
to 99%. We re-evaluate it on three public corpora under a protocol enforcing
split integrity by assertion, with an exact-binomial threshold, a group test
and a bootstrap interval on every reported figure.

**No decoder we tested transfers word identity to an unseen subject**, and we
show why. Across all 482 ordered subject pairs, not one survives correction;
every corpus's mean pair-transfer accuracy is within 0.006 of chance while every
within-subject diagonal sits above it, and a classifier-free representational
similarity analysis finds no shared geometry either. On these corpora the
failure is therefore not one of pooling: we find nothing shared to pool, which
leaves source selection and adversarial adaptation without a premise here.

**The positive controls that would validate such a pipeline do not survive
audit.** On ds003626, two electrodes on the lip decode overt speech at 0.6708
against 0.3422 for the full 128-channel scalp montage, and on two further
corpora accuracy rises monotonically with frequency into the myogenic band.

**We bound the null by measurement.** Injecting a class-dependent 8 to 30 Hz
desynchronization into real recordings, a band-power decoder reliably detects
0.54 µV over the central sensorimotor ROI, so "we found nothing" becomes
"nothing of this kind above 0.54 µV was there".

A coarse task-state contrast does generalise across unseen subjects, at 0.61
after artifact and elapsed-time controls, while content does not generalise
under any decoder we tested.
Within subject content reaches 0.3147 against a chance of 0.200, 15 of 15
subjects above threshold, on one corpus; five explanations for that ceiling are
each excluded by experiment. We also document three ways ds003626 is silently
misread, none of which is an error in the deposited data: the condition codes
are correct and counter-intuitive, the class encoding changed between releases,
and the acquisition order confounds condition with time.""",
     """Imagined-speech brain-computer interfaces are built for people who cannot
speak, and the scalp electroencephalography (EEG) literature reports
subject-dependent accuracies of 80 to 99%. We re-evaluate it on three corpora
under a protocol enforcing split integrity by assertion, with an exact-binomial
threshold, a group test and a bootstrap interval on every reported value.

No decoder we tested transfers word identity to an unseen subject. Across 482
ordered subject pairs, not one survives correction; every corpus's mean
pair-transfer accuracy is within 0.006 of chance while every within-subject
diagonal sits above it, and a classifier-free similarity analysis finds no
shared geometry. The failure is not one of pooling: we find nothing shared to
pool, leaving source selection and adversarial adaptation without a premise.

Positive controls that would validate the pipeline do not survive audit: on
ds003626, two lip electrodes decode overt speech at 0.6708 against the
128-channel montage's 0.3422, and on two further corpora accuracy rises with
frequency into the myogenic band. We bound the null by measurement: injecting a
class-dependent 8–30 Hz desynchronization into real recordings, band power
reliably detects 0.54 µV over the central sensorimotor region.

A coarse task-state contrast generalises across unseen subjects, at 0.61
after artifact and elapsed-time controls; content does not. Within subject,
content reaches 0.3147 against a chance of 0.200 on one corpus, all 15 subjects
above threshold; five explanations for that ceiling are excluded by experiment.
We also document three ways ds003626 is silently misread, none an error in the
data."""),

    ("content table: page-width version",
     "<!--table: table2_content-->",
     "<!--table: paper_a_table3_content-->\n\n<!--table: paper_a_table4_content-->"),

    ("tables section",
     """Thirteen tables appear inline at the point of first reference and are numbered
in document order. Tables 1, 3, 4, 5, 6 and 7 are generated from the run
records by `scripts/make_manuscript_assets.py`, and each cell carries the
identifier of the run that produced it.""",
     """Tables appear inline at the point of first reference and are numbered in
document order. Every reported cell is generated directly from the run records
rather than transcribed, and the identifier of the run behind each cell is
given in the supplementary material."""),

    ("code availability",
     """identifier of the run that produced it, and `scripts/verify_manuscript.py`
re-checks every stated value against its source record.""",
     """identifier of the run that produced it, and an automated checker
re-verifies every value stated in this paper against that record."""),
]

# The figure list gives each figure a caption and a repository path. A journal
# wants the caption; the path is meaningless to a reader. These markers embed
# the image with its caption and print no path.
FIG_ENTRY = re.compile(
    r"^- \*\*Figure (\d+)\*\*, (`figures/[\w.\-]+\.png`(?: and\s*\n\s*`figures/[\w.\-]+\.png`)?)\.\s*(.*?)(?=\n- \*\*Figure |\n\n|\Z)",
    re.M | re.S)
FIG_PATH = re.compile(r"`figures/([\w.\-]+)\.png`")


INLINE_FIG = re.compile(r"<!--\s*figure:\s*([\w.\-]+)")


def figures_to_markers(text: str) -> Tuple[str, int, int]:
    """
    Rewrite the Figures section so each figure is embedded exactly once.

    Three figures are already embedded inline, at the point where the text
    discusses them. Emitting a marker for those again in the figure list would
    print the same image twice in the PDF, so they are left as plain captions,
    which is what a journal's figure list is anyway.
    """
    marker = text.find("\n## Figures")
    already = set(INLINE_FIG.findall(text[:marker] if marker > 0 else ""))
    n_marker = n_caption = 0

    def one(m: re.Match) -> str:
        nonlocal n_marker, n_caption
        num, paths, caption = m.group(1), m.group(2), m.group(3)
        caption = " ".join(caption.split())
        stems = FIG_PATH.findall(paths)
        if stems[0] in already:
            n_caption += 1
            return f"**Figure {num}.** {caption}"
        n_marker += 1
        out = [f"<!--figure: {stems[0]} | **Figure {num}.** {caption}-->"]
        # A figure drawn from two panels: the caption rides on the first.
        out += [f"<!--figure: {s} | -->" for s in stems[1:]]
        return "\n\n".join(out)

    return FIG_ENTRY.sub(one, text), n_marker, n_caption


# Edits applied AFTER the renumbering pass. Anything written here that names a
# table must use Paper A's final number.
POST_SHIFT: List[Tuple[str, str, str]] = [
    ("cite the companion content table",
     """Table 3 reports the reference configuration for every corpus, condition and
protocol. Figure 2 draws the headline results together across corpora.""",
     """Table 3 reports the reference configuration for every corpus, condition and
protocol; Table 4 reports the same cells under class-balanced metrics, an exact
permutation test, and the best configuration logged for each. Figure 2 draws the
headline results together across corpora."""),

    ("place the methodology diagram as Figure 1",
     """## 3. Methods

### 3.1 Data""",
     """## 3. Methods

The protocol is the paper's central methodological claim, so Figure 1 states it
in full: what enters the pipeline, where each split is validated, and which
checks every reported number passes before it is quoted.

<!--figure: fig_methodology_protocol.svg | **Figure 1.** A leakage-free evaluation protocol. Trials from three corpora, which are analysed separately and never pooled, are preprocessed under settings fixed in advance, then given an identifier built only from provenance. One module generates every split, and a validity assertion raises, rather than warns, if a trial appears on both sides of a split, if the test subject appears in training data, if a class present in test is absent from training, if the validation set is empty, or if the test set holds a single class; a split that passes emits a hash of its sorted identifiers. Model selection, early stopping and decision thresholds draw on training subjects alone, and the held-out trials are scored once. Every reported figure then carries the statistics, the shuffle-label control, the measured sensitivity bound and the provenance record shown in the enforcement band.-->

### 3.1 Data"""),

    # Anchored on the heading: the headline figure's caption appears twice, in
    # its inline marker and again in this list, so the caption alone is not a
    # unique target.
    ("add Figure 1 to the figure list",
     """## Figures

**Figure 2.** (a) word identity""",
     """## Figures

**Figure 1.** A leakage-free evaluation protocol: the five stages of the
pipeline, the split-validity gate that aborts a run rather than warning, and
the enforcement checks applied to every reported number.

**Figure 2.** (a) word identity"""),

    # Section 4.2 opened on 0.3815, the 62-100 Hz cell the paper itself calls
    # myogenic, while the abstract, Table 2 and Table 3 all report the
    # within-subject positive as the reference configuration. Leading with the
    # maximum is the defect this paper criticises in others.
    ("section 4.2 leads with the reference configuration, not the maximum",
     """BCIC2020-3 is the exception: 0.3815 against a chance of 0.200, with all 15
subjects above threshold.""",
     """BCIC2020-3 is the exception. Under the pre-specified 1 to 45 Hz reference
configuration it reaches 0.3273 against a chance of 0.200, with 14 of 15
subjects above threshold, and under the honest protocol 0.3147 with all 15
above it. The highest cell logged on this corpus, 0.3815, comes from a 62 to
100 Hz band: it belongs to Table 7's artifact analysis and is not a content
result."""),

    # A fifth positive is now reported (Section 5.4), so "every positive result"
    # and "any of the four" were both false, and its control ran 50 draws
    # because every draw retrains a network.
    ("table 2 caption covers both draw counts",
     """**Table 2.** Shuffle-label controls for every positive result reported here. Labels are permuted within subject over 200 draws and the identical pipeline re-run.""",
     """**Table 2.** Shuffle-label controls for every positive result reported here. Labels are permuted within subject and the identical pipeline re-run: 200 times, or 50 times for the network whose every draw is a full retrain."""),

    ("table 2 gains the fifth control",
     """| 0.3147 | 0.200 | 0.1969 | 0.2057 | passes |""",
     """| 0.3147 | 0.200 | 0.1969 | 0.2057 | passes |
| BCIC2020-3 within-subject, ShallowFBCSPNet, 50 draws (§5.4) | 0.2438 | 0.200 | 0.1959 | 0.2035 | passes |"""),

    ("the floor sentence counts five controls, not four",
     """No draw out of 200 reached the observed value in any of the four, so each
empirical *p* sits at its floor of 1/(*n*+1) = 0.005 rather than at a value the
data could distinguish further.""",
     """No draw reached the observed value in any of the five, so each empirical *p*
sits at its floor of 1/(*n*+1): 0.005 for the four controls of 200 draws and
0.020 for the one of 50, rather than at a value the data could distinguish
further."""),

    ("three within-subject nulls now land below chance",
     """while both
within-subject nulls land *below* it (0.3317 against 0.3333; 0.1969 against
0.2000)""",
     """while the
within-subject nulls land *below* it (0.3317 against 0.3333; 0.1969 and 0.1959
against 0.2000)"""),

    # The figures were compiled from several papers, none named in this project,
    # so the precision is not attributable. The mode is the claim; Section 2.3
    # is where it is examined.
    ("an external accuracy we cannot attribute is not quoted to four figures",
     """Several later papers
report *subject-independent* binary accuracies of 99.88–99.92%.""",
     """Several later papers
report *subject-independent* binary accuracies above 99%. We treat that as a
mode in the literature, examined in Section 2.3, rather than attribute it to
any single study."""),

    # Section 4.1 quoted the best logged cell (0.2655, 8-30 Hz, 1 of 10) while
    # Table 3 reports that row's reference configuration (0.2595, 2 of 10).
    # Both numbers are correct; leading with the maximum is not. Same defect as
    # the BCIC sentence above, and the same remedy.
    ("section 4.1 leads with the reference configuration for ds003626 too",
     """**Inner speech does not decode within subject either**, on the corpus where
that has been most reported. The ds003626 inner-speech figure of 0.2655 sits
below its 0.305 threshold with 1 of 10 subjects clearing.""",
     """**Inner speech does not decode within subject either**, on the corpus where
that has been most reported. Under the reference configuration the ds003626
inner-speech figure is 0.2595, below its 0.305 threshold with 2 of 10 subjects
clearing; the best cell logged for that row, 0.2655 in 8 to 30 Hz, sits below
the same threshold with 1 of 10."""),

    # The BCIC comparison in Section 5.3 carefully spans two configurations and
    # names the honest protocol; the ds003626 comparison quoted our maximum
    # against the comparator's single figure. Compare like with like.
    # The "independent replication reporting 25.10% on ds003626" does not
    # exist. The figure comes from Gasparini, Cazzaniga & Saibene (2022),
    # arXiv:2210.06472, where 25.1% is a SIX-class result on a different
    # corpus; their ds003626 four-class figures are 36.1% (BiLSTM), 30.4%,
    # 27.9% and 26.2%. So the number was not independent of a source already
    # cited, not four-class, not ds003626, and not at chance: six classes put
    # chance near 16.7%. Verified against the arXiv record before removal.
    ("2.2 drops a replication that does not exist",
     """ An independent replication on
ds003626 reports 25.10% ± 4.5 on the 4-class inner-speech task.""",
     ""),

    ("4.1 drops the same claim",
     """This is consistent
with the independent replication (25.10%), and note that van den Berg's 29.67%""",
     """Note that van den Berg's 29.67%"""),

    # With that source read correctly, ds003626 cannot appear in a list of
    # comparisons we match or exceed: both published figures are above ours.
    ("5.3 states the ds003626 comparison as the source actually supports it",
     """29.8 to 32.7% against 25.7 to 30.2%
within-subject on BCIC2020-3; 26.55% against 25.10% on ds003626; chance against
chance cross-subject on both.""",
     """29.8 to 32.7% against 25.7 to 30.2%
within-subject on BCIC2020-3, and chance against chance cross-subject on both.
No leakage-audited re-analysis of the ds003626 four-class task exists at our
protocol, and the published figures there both sit above ours: van den Berg's
29.67%, which is itself below the exact-binomial threshold, and Gasparini et
al.'s 36.1%."""),

    ("2.1 gives the verified figure rather than an approximation",
     """Gasparini et
al. (2022) report approximately 36% with a BiLSTM.""",
     """Gasparini et
al. (2022) report 36.1% with a BiLSTM."""),

    # The listed title and venue could not be corroborated from the arXiv
    # record, which shows no published version. The entry now names the work
    # the 36.1% actually comes from.
    ("the Gasparini reference names the work the figure comes from",
     """- Gasparini, F. et al. (2022). Inner speech classification using EEG signals: a
  deep learning approach. *IEEE MetroXRAINE*.""",
     """- Gasparini, F., Cazzaniga, E. & Saibene, A. (2022). Inner speech recognition
  through electroencephalographic signals. arXiv:2210.06472.
  doi:10.48550/arXiv.2210.06472"""),

    # The competition figures were stated with no source at all. Both come from
    # the competition's own review paper, verified against the published
    # article: 82.6% for the winner, 75.5% for the runner-up.
    ("2.1 attributes the competition figures",
     """**BCI Competition 2020, Track 3** provides 15 subjects and five imagined
phrases. The winning entry reported 82.6%; the runner-up 75.5%.""",
     """**BCI Competition 2020, Track 3** provides 15 subjects and five imagined
phrases. The competition review (Jeong et al. 2022) reports 82.6% for the
winning entry and 75.5% for the runner-up."""),

    ("the competition review joins the reference list",
     """- Lawhern, V. J. et al. (2018). EEGNet: a compact convolutional neural network""",
     """- Jeong, J.-H., Cho, J.-H., Lee, Y.-E., Lee, S.-H., Shin, G.-H., Kweon, Y.-S.,
  Millan, J. del R., Muller, K.-R. & Lee, S.-W. (2022). 2020 International
  brain-computer interface competition: a review. *Front Hum Neurosci*
  16:898300. doi:10.3389/fnhum.2022.898300
- Lawhern, V. J. et al. (2018). EEGNet: a compact convolutional neural network"""),

    # Both re-analyses were described anonymously although both are in the
    # reference list, which also left them listed but never cited. A reader
    # cannot check a comparison against an unnamed source.
    # "under two decoders" contradicted the sentence immediately after it,
    # which lists band power, Riemannian covariance, two deep architectures and
    # the phase family, and the "five decoders" stated in the contributions.
    # Cross-subject content cells exist for band power, EEGNet, phase features,
    # ShallowFBCSPNet, EEG Conformer, connectivity and coupling, and not one
    # produced a surviving result.
    # "Each contrast is run twice" is contradicted later in the same section:
    # one contrast has no phoneme-only form, because holding out its single
    # positive phoneme leaves nothing positive to train on. The later paragraph
    # explains that properly; this sentence should not assert otherwise first.
    # With every figure now embedded at its first citation, the end list would
    # render each of them a second time. It goes, and the Tables note with it:
    # its one useful sentence, that each cell names the run behind it, is
    # already in the Code availability statement.
    ("the end list of figures and tables is removed",
     """## Figures

**Figure 1.** A leakage-free evaluation protocol: the five stages of the
pipeline, the split-validity gate that aborts a run rather than warning, and
the enforcement checks applied to every reported number.

**Figure 2.** (a) word identity, within- versus cross-subject, per corpus; (b) the frequency ladder; (c) the detection floor.
<!--figure: fig_pairwise_battery | **Figure 3.** Pairwise separability across corpora and protocols.-->
<!--figure: fig_per_word_pairwise | **Figure 4.** Every BCIC2020-3 phrase pair, band-split, within- versus cross-subject.-->
<!--figure: fig_per_word_confusion | **Figure 5.** Per-word confusion matrices for the headline content cells.-->
<!--figure: fig_status_c8 | **Figure 6.** The ds003626 overt control: channel subsets and bands.-->
<!--figure: fig_s17_spoken_validation | **Figure 7.** The KaraOne spoken battery.-->
<!--figure: fig_status_detection_floor | **Figure 8.** Sensitivity and the capacity artifact.-->

<!--figure: fig_status_capacity | -->
**Figure 9.** Cross-subject transfer matrices for all three corpora, with the pair-transfer distribution against each subject's own within-subject accuracy (§4.7).
**Figure 10.** Time-resolved decoding, 500 ms windows in 50 ms steps, cluster-corrected over the time axis (§4.8).

## Tables

Tables appear inline at the point of first reference and are numbered in
document order. Every reported cell is generated directly from the run records
rather than transcribed, and the identifier of the run behind each cell is
given in the supplementary material.

""",
     ""),

    # ---- JNE: "Figures and tables should be embedded at the appropriate point
    # within the text, rather than placed at the end of the manuscript." Six
    # figures sat in an end list. They are placed after the paragraph that
    # first cites them, which groups them three ways: 3, 4 and 5 share a
    # paragraph in 4.2; 6 and 7 share a sentence in 4.4; 8 stands alone in 4.5
    # and carries two panels. ------------------------------------------------
    ("figures 3, 4 and 5 embedded where 4.2 cites them",
     """Table 5 gives the pairwise battery. Figure 3 plots it across corpora and
protocols, Figure 4 breaks the BCIC2020-3 phrase pairs down by band, and
Figure 5 shows the per-word confusion matrices behind these cells.""",
     """Table 5 gives the pairwise battery. Figure 3 plots it across corpora and
protocols, Figure 4 breaks the BCIC2020-3 phrase pairs down by band, and
Figure 5 shows the per-word confusion matrices behind these cells.

<!--figure: fig_pairwise_battery | **Figure 3.** Pairwise separability across corpora and protocols.-->

<!--figure: fig_per_word_pairwise | **Figure 4.** Every BCIC2020-3 phrase pair, band-split, within- versus cross-subject.-->

<!--figure: fig_per_word_confusion | **Figure 5.** Per-word confusion matrices for the headline content cells.-->"""),

    ("figures 6 and 7 embedded where 4.4 cites them",
     """Table 7 reports the artifact controls, Figure 6 the ds003626 channel and band
breakdown, and Figure 7 the KaraOne spoken battery.""",
     """Table 7 reports the artifact controls, Figure 6 the ds003626 channel and band
breakdown, and Figure 7 the KaraOne spoken battery.

<!--figure: fig_status_c8 | **Figure 6.** The ds003626 overt control: channel subsets and bands.-->

<!--figure: fig_s17_spoken_validation | **Figure 7.** The KaraOne spoken battery.-->"""),

    ("figure 8 embedded where 4.5 cites it",
     """Table 8 reports the sensitivity analysis and Figure 8 plots the detection floor
against the capacity artifact.""",
     """Table 8 reports the sensitivity analysis and Figure 8 plots the detection floor
against the capacity artifact.

<!--figure: fig_status_detection_floor | **Figure 8.** Sensitivity and the capacity artifact.-->

<!--figure: fig_status_capacity | -->"""),

    # ---- JNE back matter. IOP's order is Conclusion, Acknowledgements,
    # Ethical statement, References, and it requires funding, conflicts and
    # author contributions to appear in the Acknowledgements. The statements
    # are lifted out of their old position and re-inserted BEFORE the reference
    # list, which is never touched: the list itself is not part of either
    # anchor. Funding is confirmed as none (author, 2026-09-11). ------------
    ("back matter: statements lifted from after the references",
     """---

## Data availability

All three corpora are publicly available and no new data were collected.
BCI Competition 2020 Track 3 is distributed by the competition organisers;
ds003626 is on OpenNeuro (doi:10.18112/openneuro.ds003626.v2.1.2, and see the
version caveat in §3.1); KaraOne is distributed by the University of Toronto.
Derived caches, per-run records and the generated tables are included with the
analysis code.

## Code availability

All analysis code, the 1,890 append-only run records, the split hashes and the
scripts that generate every table and figure in this paper are available at
[repository URL to be inserted on acceptance]. Each reported number carries the
identifier of the run that produced it, and an automated checker
re-verifies every value stated in this paper against that record.

## Ethics

This study analyses only publicly released, de-identified datasets whose
original collection was approved by the respective institutional ethics boards
and is documented in the corresponding dataset publications. No new human data
were collected and no additional ethical approval was required.

## Funding

This research received no specific grant from any funding agency in the public,
commercial, or not-for-profit sectors.

## Author contributions (CRediT)

**B.I.A.**: conceptualisation, methodology, software, formal analysis,
investigation, data curation, writing (original draft), visualisation.
**O.O.**: conceptualisation, methodology, supervision, writing (review and
editing).

## Competing interests

The authors declare no competing interests.
""",
     ""),

    ("back matter: acknowledgements and statements before the references",
     """## References""",
     """## Acknowledgements

This research received no specific grant from any funding agency in the public,
commercial, or not-for-profit sectors.

The authors declare no conflicts of interest. No employment, consulting fees,
industrial research contracts, stock ownership, equity interests,
patent-licensing arrangements or honoraria bear on this work.

Author contributions, following the CRediT taxonomy. **B.I.A.**:
conceptualisation, methodology, software, formal analysis, investigation, data
curation, writing (original draft), visualisation. **O.O.**: conceptualisation,
methodology, supervision, writing (review and editing).

## Ethical statement

This study analyses only publicly released, de-identified datasets whose
original collection was approved by the respective institutional ethics boards
and is documented in the corresponding dataset publications. No new human data
were collected and no additional ethical approval was required.

## Data availability

All three corpora are publicly available and no new data were collected.
BCI Competition 2020 Track 3 is distributed by the competition organisers;
ds003626 is on OpenNeuro (doi:10.18112/openneuro.ds003626.v2.1.2, and see the
version caveat in §3.1); KaraOne is distributed by the University of Toronto.
Derived caches, per-run records and the generated tables are included with the
analysis code.

## Code availability

All analysis code, the 1,890 append-only run records, the split hashes and the
scripts that generate every table and figure in this paper are available at
[repository URL to be inserted on acceptance]. Each reported number carries the
identifier of the run that produced it, and an automated checker re-verifies
every value stated in this paper against that record.

## References"""),

    # ---- Flow read-through (2026-09-15). ----------------------------------
    ("3.1 opens with a sentence rather than a fragment",
     """Three corpora, all
covert speech, plus the overt conditions of ds003626 and KaraOne used as
positive controls in §4.4.""",
     """All three corpora are covert speech; the overt conditions of ds003626 and
KaraOne serve as the positive controls examined in §4.4."""),

    # A verbless fragment followed the table it described.
    ("4.3 introduces its table in one sentence",
     """Table 6 reports every alignment cell.

<!--table: table3_alignment-->

Euclidean Alignment (transductive, and
inductive at K = 10/20/40) and Riemannian re-centring, fitted per subject from
that subject's own trials with no shared reference and no labels, over three
corpora under LOSO.""",
     """Table 6 reports every alignment cell: Euclidean Alignment, transductive and
inductive at K = 10, 20 and 40, and Riemannian re-centring, each fitted per
subject from that subject's own trials with no shared reference and no labels,
over three corpora under LOSO.

<!--table: table3_alignment-->"""),

    # "At or below chance" did not survive its own numbers: KaraOne's mean
    # pair transfer is +0.0027, above chance. All three are within 0.006 of it.
    ("4.7 states the pair-transfer means precisely",
     """significance test is the direction: every mean pair-transfer accuracy sits *at
or below* chance (−0.0004, −0.0052, +0.0027) while every within-subject
diagonal sits above it (+0.1273, +0.0095, +0.0486).""",
     """significance test is the direction: every mean pair-transfer accuracy sits
within 0.006 of chance (−0.0004, −0.0052, +0.0027), two of the three below it,
while every within-subject diagonal sits above it (+0.1273, +0.0095, +0.0486)."""),

    ("3.2 names the corpus that needed the 256 Hz cache",
     """fixed a priori (Table 1); they were never selected on accuracy. One corpus
required a purpose-built 256 Hz / 1–100 Hz cache to examine frequencies above
45 Hz, and one 512 Hz / 1–200 Hz cache was built for KaraOne for the same
reason.""",
     """fixed a priori (Table 1); they were never selected on accuracy. BCIC2020-3
required a purpose-built 256 Hz / 1–100 Hz cache to examine frequencies above
45 Hz, and KaraOne a 512 Hz / 1–200 Hz cache for the same reason."""),

    ("3.3 lists all five checks the split assertion makes",
     """absent from train; or if the validation set is empty for a model that performs
selection.""",
     """absent from train; if the test set holds a single class, which cannot be
scored; or if the validation set is empty for a model that performs selection."""),

    ("3.7 gives the run count on record",
     """1,405 runs underlie this paper.""",
     """The project's record holds 1,890 runs."""),

    # Two figures were embedded but never cited in the running text; each
    # caption was its only mention.
    ("4.7 cites the transfer-matrix figure",
     """5-fold cross-validation rather than by self-transfer.""",
     """5-fold cross-validation rather than by self-transfer. Table 10 and Figure 9
give the result."""),

    ("4.8 cites the time-resolved figure",
     """**The analysis window is not wrong.** No window in this study had ever been
optimised; KaraOne averages band power over 5.0 s.""",
     """**The analysis window is not wrong.** No window in this study had ever been
optimised; KaraOne averages band power over 5.0 s. Figure 10 shows the
time-resolved curves."""),

    # ---- JNE: the paper must fit 12,000 words. Cuts remove duplication and
    # move detail to the supplement; no claim and no number is dropped. ------

    # Two errors in one sentence: the maximum-over-configurations column is in
    # Table 4, not Table 2 (the shuffle controls), and the honest cells are not
    # "up to 0.013 higher" but identical (0.3147, 0.2786 against 0.2788, and
    # 0.2583). It is the MAXIMA that are up to 0.013 higher: 0.3278 against
    # 0.3147, 0.2814 against 0.2786, 0.2714 against 0.2583.
    ("4.8 names the column that reports maxima, and what is higher",
     """the fixed comparator every rung below is measured against; the best logged
config column of Table 3 instead reports the maximum over all logged
configurations, and those maxima run up to 0.013 higher.""",
     """the fixed comparator every rung below is measured against; the best logged
config column of Table 4 instead reports the maximum over all logged
configurations, and those maxima run up to 0.013 higher."""),

    # The multi-condition experiment is a table and three paragraphs supporting
    # one conclusion: the corpus's own idle data does not substitute for trial
    # count. The conclusion and the reason stay; the design detail and the
    # per-arm numbers move to the supplement.
    ("4.8 summarises the multi-condition test, detail to the supplement",
     """ds003626 permits a direct test of it, because the corpus records the same four
Spanish words under three conditions. Its inner-speech task trains on 2,236
trials while 1,128 pronounced and 2,276 visualized trials sit unused, on the
same ten subjects, the same three sessions, the same electrodes and the same
1.0 to 3.5 s window. Those trials can therefore be added as additional
training rows carrying the same labels. The test set remains inner-speech
trials only and the split is drawn on inner trials alone, so it is identical to
the baseline's.

**Table 12.** Multi-condition training: adding ds003626's unused pronounced and visualized recordings of the same four words.

| training set | rows per fold | multiplier | accuracy | vs baseline | subj ≥ thr | q |
|---|---|---|---|---|---|---|
| inner only | 149 | 1.00 | 0.2788 | reference | 2/10 | n/a |
| + pronounced | 224 | 1.50 | 0.2765 | −0.0023 | 2/10 | 1.000 |
| + visualized | 301 | 2.02 | 0.2672 | −0.0116 | 1/10 | 0.463 |
| + both | 376 | **2.52** | 0.2705 | −0.0083 | 0/10 | 0.648 |

**Two and a half times the training data changes nothing.** Every arm is
nominally negative and none approaches significance on a paired per-subject
test. Arms were run separately rather than pooled because §4.4 establishes that
the pronounced condition is myogenic, so a gain would have had to be
attributable to a source; none arose to attribute. Extra trials were restricted
to sessions already present in the training fold, since adding them from the
held-out session would supply that session's electrode placement and drift and
would have appeared as a clean gain.

This does not show that trial count is irrelevant. It shows that the *kind* of
additional data this corpus offers does not substitute for it: trials of the
same words under a different condition carry a domain shift that costs at least
as much as the extra rows buy. The remedy the evidence points to is more trials
of the target condition itself, or a method that extracts more from few trials
than any tested here.""",
     """ds003626 permits a direct test of it, because the corpus records the same four
Spanish words under three conditions: its inner-speech task trains on 2,236
trials while 1,128 pronounced and 2,276 visualized trials of the same words, on
the same subjects, sessions and electrodes, sit unused. Adding them as training
rows while testing on inner-speech trials alone takes the training set to two
and a half times its size and **changes nothing**: every arm is nominally
negative and none approaches significance on a paired per-subject test
(supplementary section S3).

This does not show that trial count is irrelevant. It shows that the *kind* of
additional data this corpus offers does not substitute for it: trials of the
same words under a different condition carry a domain shift that costs at least
as much as the extra rows buy. The remedy the evidence points to is more trials
of the target condition itself, or a method that extracts more from few trials
than any tested here."""),

    # 4.10's negative control and its validation are method rather than result:
    # the text keeps what each established and the supplement keeps the numbers.
    ("4.10 summarises the negative control and the validation",
     """**Only lagged measures are used, and this is not a refinement.** Every cache is
common-average referenced, which injects a shared component into every channel
and so manufactures zero-lag phase agreement between electrodes that share
nothing. The phase-locking value is implemented solely as a negative control and
is required to fail where the others hold: on a pure zero-lag common source it
reads 0.75 against 0.05 for imaginary coherency, and under common-average
referencing with one high-amplitude channel it inflates by 0.48 while all three
lagged measures move slightly negative.

**Two of the three families were validated against injected ground truth before
being run on real data.** A class-dependent inter-region phase lag and a
class-dependent coupling phase were injected into the real recordings by the
mechanism of §4.5, with band power preserved in both cases. Connectivity
recovers the lag at an F of 1786 against 4.9 on the uninjected substrate, and
coupling recovers its effect at 12.1 against 2.5, while band power over the
same region stays at an F of 0.89 to 0.90 in both. So a null from these two families is a
statement about the recordings rather than about the implementation. That is
the same distinction §4.5 draws for amplitude, and it is the one a null needs:
without it, "the feature found nothing" and "the feature does not work" are
indistinguishable.""",
     """**Only lagged measures are used, and this is not a refinement.** Every cache is
common-average referenced, which injects a shared component into every channel
and so manufactures zero-lag phase agreement between electrodes that share
nothing. The phase-locking value is implemented solely as a negative control and
is required to fail where the lagged measures hold, which it does
(supplementary section S4).

**Two of the three families were validated against injected ground truth before
being run on real data.** A class-dependent inter-region phase lag and a
class-dependent coupling phase were injected into the real recordings by the
mechanism of §4.5, with band power preserved in both cases; connectivity
recovers the lag (ANOVA F 1786 against 4.9 uninjected) and coupling recovers its
effect (12.1 against 2.5), while band power over the same region stays at 0.89
to 0.90 in both (S4). So a null from these two families is a
statement about the recordings rather than about the implementation. That is
the same distinction §4.5 draws for amplitude, and it is the one a null needs:
without it, "the feature found nothing" and "the feature does not work" are
indistinguishable."""),

    # The parameter-count inversion is three paragraphs of argument supporting
    # one sentence of conclusion. The argument moves to the supplement; the
    # conclusion, and the tripwire it trips, stay in the text.
    ("4.8 summarises the synthetic control, detail to the supplement",
     """The synthetic control supports the same conclusion from the opposite
direction, and this is the strongest form the argument takes because the ground
truth is known. On the injected arrays of §4.5 the effect is identical under
both protocols by construction, so any difference between them cannot be a
difference in signal. What differs is the number of training rows: about 179 per
within-subject fold against about 2,012 per LOSO fold. At k = 0.40 the three
decoders order themselves exactly by parameter count. Band-power logistic
regression, 512 parameters, gives 0.9304 within subject against 0.7715 under
LOSO, a normal ordering of −0.159. ShallowConvNet, 6,885 parameters, gives
0.4590 against 0.7370, inverted by +0.278. EEGNet at `F1 = 16, D = 4`, 17,188
parameters, gives 0.2579 against 0.6618, inverted by +0.404. The ordering is
monotone in parameter count and the inversion is largest where parameters per
training row is largest, at 96 for EEGNet against 2.9 for band power.

**LOSO exceeding within-subject is a leakage tripwire in our own protocol
(§3.3), and here it is neither leakage nor signal.** The splits are asserted
valid and the effect is the same in both arms; the ordering flips purely because
one arm has eleven times more training data. It is therefore direct evidence for
the fifth elimination: on this pipeline, at these trial counts, training-set size
dominates within-subject performance strongly enough to reverse the ordering that
signal alone would produce. Every model complex enough to exploit cross-subject
data is starved by a single subject's trials.""",
     """The synthetic control supports the same conclusion from the opposite
direction, and this is the strongest form the argument takes because the ground
truth is known. On the injected arrays of §4.5 the effect is identical under
both protocols by construction, so any difference between them cannot be a
difference in signal; what differs is the number of training rows, about 179 per
within-subject fold against about 2,012 per LOSO fold. At a fixed injected
effect the three decoders then order themselves exactly by parameter count, and
the cross-subject arm beats the within-subject arm for the two larger models
(supplementary section S2).

**LOSO exceeding within-subject is a leakage tripwire in our own protocol
(§3.3), and here it is neither leakage nor signal.** The splits are asserted
valid and the effect is the same in both arms; the ordering flips purely because
one arm has eleven times more training data. Every model complex enough to
exploit cross-subject data is starved by a single subject's trials."""),

    # 3.5 described the shuffle control twice, in consecutive paragraphs, and
    # made the below-chance-null point twice with different measurements. The
    # merged version keeps both sets of numbers.
    ("3.5 states the shuffle-control procedure once",
     """**Shuffle controls.** Labels are permuted within subject and the identical
pipeline re-run, building an empirical null. The verdict is the null's *mean*
against chance, not whether a single draw cleared a threshold, under a clean
pipeline roughly 5% of draws exceed the α = 0.05 threshold by construction.

One asymmetry must be stated because it changes how the empirical p-value reads.
Under leave-one-subject-out, nulls land on chance (measured: 0.4999 over 40
cells). Under within-subject k-fold they land *below* chance (0.4910 over 40
cells), because permuting a subject's labels and then training on that same
subject's remaining folds does not merely remove signal, it trains the model on
actively misleading labels, and the fitted model transfers that anti-correlation
to the held-out fold. The empirical p is therefore anti-conservative as a test
against chance under within-subject protocols. **We use the binomial threshold
and the group test for "is this above chance", and the shuffle control for the
separate question of whether the pipeline manufactures signal from permuted
labels.**

#### Shuffle-label controls

Every positive result reported here carries a shuffle-label control. Labels are
permuted **within subject** and the identical pipeline re-run 200 times, or 50 times for the network whose every draw is a full
retrain; permuting globally would also destroy the subject structure, so an inflated
null could arise from that rather than from the class labels. The observed
value is recomputed by the same code path as the null draws rather than copied
from the parent run, so a change to a loader or a default cannot make the two
incomparable. A result is marked invalid if the null's *mean* is significantly
above chance, or if the observed value fails to exceed the null's 95th
percentile.""",
     """#### Shuffle-label controls

Every positive result reported here carries one. Labels are permuted **within
subject** and the identical pipeline re-run; permuting globally would also
destroy the subject structure, so an inflated null could arise from that rather
than from the class labels. The observed value is recomputed by the same code
path as the null draws rather than copied from the parent run, so a change to a
loader or a default cannot make the two incomparable. A result is marked
invalid if the null's *mean* is significantly above chance, or if the observed
value fails to exceed the null's 95th percentile. The verdict is that mean
rather than whether a single draw cleared a threshold, because under a clean
pipeline roughly 5% of draws exceed the α = 0.05 threshold by construction."""),

    ("3.5 makes the protocol-asymmetry point once, keeping both measurements",
     """The null means also reproduce a protocol asymmetry we rely on when reading
them. The two cross-subject nulls land *on* chance (0.4988, 0.4998), while the
within-subject nulls land *below* it (0.3317 against 0.3333; 0.1969 and 0.1959
against 0.2000), because a within-subject permutation leaves the model free to learn a
subject's idiosyncratic mapping and then scores it against labels that no
longer follow it. An empirical *p* is therefore anti-conservative within
subject, which is why the null mean against chance is the statistic we use.""",
     """The null means reproduce a protocol asymmetry we rely on when reading them,
and it holds well beyond this table. Cross-subject nulls land *on* chance
(0.4988 and 0.4998 here, 0.4999 across 40 further cells), while within-subject
nulls land *below* it (0.3317 against 0.3333, and 0.1969 and 0.1959 against
0.2000 here, 0.4910 across 40 further cells). Permuting a subject's labels and
then training on that subject's remaining folds does not merely remove signal:
it trains the model on actively misleading labels and carries that
anti-correlation to the held-out fold. An empirical *p* is therefore
anti-conservative within subject, which is why we use the binomial threshold
and the group test for "is this above chance", and the shuffle control for the
separate question of whether the pipeline manufactures signal."""),

    # The Conclusion said "Four explanations ... and five were excluded", then
    # listed five. Section 4.8 says five throughout. Condensed from 794 words,
    # which re-argued each finding, to a statement of them.
    ("6 restated at journal length, and the four/five contradiction removed",
     """We set out to establish what survives when imagined-speech decoding is
evaluated under a protocol that enforces split integrity by assertion rather
than by convention, and that attaches an exact-binomial threshold, a
group-level test and a bootstrap interval to every number. The answer is
specific, and it is not simply "less than the literature reports".

**Across subjects, we find nothing to transfer.** This is the finding we
regard as the paper's principal result, and it is stronger than the null it
replaced. Over 482 ordered subject pairs on three corpora, trained on one
subject and tested on another, not one survives correction, and every corpus's
mean pair-transfer accuracy sits within 0.006 of its own chance level while every
within-subject diagonal sits above it. A representational similarity analysis
that uses no classifier at all, and therefore cannot be blamed on one, finds
no shared geometry either. The consequence is not that pooling was implemented
badly. On these corpora source-subject selection has nothing to select from,
because selection presupposes informative sources and we find none; and
adversarial domain adaptation loses its premise, because aligning
representations that share no class structure aligns noise. We therefore report
the cross-subject result as a property of these data, as measured here, rather
than as a list of methods that failed.

**Within subjects, the ceiling is low and we can say why it is not.** Five
explanations were each given an experiment capable of overturning them, and
all five were excluded: the pipeline is not broken, since the identical code
decodes experimental condition at 0.6079 with every subject above threshold;
features do not outnumber trials in any way that matters, since every one of
twenty dimensionality reductions loses and the best rows-per-feature cell in
the grid is the worst-performing; per-channel power does not miss the
cross-channel term, since none of 23 Riemannian configurations beats it; and
the analysis window is not wrong, since no 500 ms window beats the full trial
even when chosen with hindsight; and the corpus's own idle data does not
substitute for trial count, since adding ds003626's unused pronounced and
visualized recordings of the same four words, two and a half times the training
rows, moves nothing. Two of those five inverted our own predictions, and we
report them as prominently as the confirmations. What
remains is trial count of the target condition: more trials per class, or a
model that extracts more from the few available than any tested here.

**The positive controls that would ordinarily validate such a pipeline do not
survive audit**, and this is the finding with the most immediate consequences
for others. Overt-speech decoding on ds003626 is reproduced, and exceeded, by
two electrodes on the lip; overt speech on KaraOne and imagined speech on
BCIC2020-3 both show accuracy rising monotonically with frequency into the
myogenic band. A field that reports 80 to 99% on these corpora, and that
proposes to serve users with no articulatory control, should report
band-limited and artifact-channel controls as a matter of course. A decoder
validated on healthy speakers by a signal the target population cannot produce
will fail precisely where it is needed.

**Three ways ds003626 is silently misread**, and we correct all three. None is
an error in the deposited data: the authors' own protocol source, marker
definitions and events decoder are mutually consistent and correct throughout.
Each is a hazard for a re-user, and we made the first of them ourselves. The
condition mapping is `0 = pronounced,
1 = inner`, the opposite of the intuitive reading; the class encoding changed
between OpenNeuro releases so that a pipeline written against the earlier one
discards a class and a quarter of all trials without raising an error; and the
conditions are acquired in contiguous blocks, so condition is a deterministic
function of time-in-session and any condition-decoding result on this corpus
is partly a time result.

**What would change these conclusions.** The amplitude sensitivity bound is
specific to band-power effects of 0.54 µV and above. Phase, connectivity and
cross-frequency coupling are no longer outside it: §4.10 computes all three and
bounds them separately. The trial
counts here range from 12 to 80 per class per subject, and the single variable
that orders our three corpora is that count, so a corpus with substantially
more trials per class is the experiment most likely to overturn the
within-subject ceiling. The cross-subject result depends less on the choice of
decoder, since the similarity analysis uses none, but it remains a measurement
made with the representations computed here. We would regard either a decoder
that transfers to unseen subjects under the split integrity used here, or
shared cross-subject structure measured without a classifier, with artifact
channels controlled in both cases, as the finding that reopens the question.""",
     """We set out to establish what survives when imagined-speech decoding is
evaluated under a protocol that enforces split integrity by assertion rather
than by convention, and that attaches an exact-binomial threshold, a
group-level test and a bootstrap interval to every number.

**Across subjects, we find nothing to transfer.** Over 482 ordered subject
pairs on three corpora, not one survives correction; every corpus's mean
pair-transfer accuracy sits within 0.006 of its own chance level while every
within-subject diagonal sits above it, and a representational similarity
analysis that uses no classifier finds no shared geometry either. The
consequence is not that pooling was implemented badly: source-subject selection
has nothing to select from, and adversarial domain adaptation loses its premise,
because aligning representations that share no class structure aligns noise. We
report this as a property of these data, as measured here, rather than as a list
of methods that failed.

**Within subjects, the ceiling is low, and five explanations for it are each
excluded by experiment.** The pipeline is not broken, since the identical code
separates the three ds003626 conditions at 0.6079 with every subject above
threshold. Features do not outnumber trials in any way that matters, since
every one of twenty dimensionality reductions loses, the best rows-per-feature
cell being the worst-performing. Per-channel power does not miss the
cross-channel term, since none of 23 Riemannian configurations beats it. The
analysis window is not wrong, since no 500 ms window beats the full trial even
when chosen with hindsight. And the corpus's own idle data does not substitute
for trial count, since two and a half times the training rows moves nothing.
Two of the five inverted our own predictions, and we report them as prominently
as the confirmations. What remains is trial count of the target condition.

**The positive controls that would ordinarily validate such a pipeline do not
survive audit**, and this is the finding with the most immediate consequences
for others. Overt-speech decoding on ds003626 is reproduced, and exceeded, by
two electrodes on the lip; overt speech on KaraOne and imagined speech on
BCIC2020-3 both show accuracy rising monotonically with frequency into the
myogenic band. A field that reports 80 to 99% on these corpora, and that
proposes to serve users with no articulatory control, should report
band-limited and artifact-channel controls as a matter of course. A decoder
validated on healthy speakers by a signal the target population cannot produce
will fail precisely where it is needed.

**Three ways ds003626 is silently misread**, none an error in the deposited
data: the condition mapping is the opposite of the intuitive reading; the class
encoding changed between OpenNeuro releases, so a pipeline written against the
earlier one discards a class and a quarter of all trials without raising an
error; and the conditions are acquired in contiguous blocks, making condition a
deterministic function of time-in-session.

**What would change these conclusions.** The amplitude bound is specific to
band-power effects of 0.54 µV and above; phase, connectivity and coupling are
bounded separately in §4.10. Trial counts here range from 12 to 80 per class
per subject, and that count is the single variable ordering the three corpora,
so a corpus with substantially more trials per class is the experiment most
likely to overturn the within-subject ceiling. We would regard either a decoder
that transfers to unseen subjects under the split integrity used here, or
shared cross-subject structure measured without a classifier, with artifact
channels controlled in both cases, as the finding that reopens the question."""),

    # Both of these pointed at the myogenic-controls section. The prompt-type
    # diagnostic (0.8371) and the phoneme-only cache control are reported in
    # Section 2.3. The other three references to 4.4 in the paper are correct,
    # so this is a slip rather than a systematic mis-numbering.
    ("4.9 points the prompt-type figure at the section that reports it",
     """subjects in these
data (§4.4), a contrast carrying""",
     """subjects in these
data (§2.3), a contrast carrying"""),

    ("4.9 points the phoneme-only control at the section that reports it",
     """the prompt-type artifact §4.4
identifies. There the control was a separate phoneme-only cache""",
     """the prompt-type artifact §2.3
identifies. There the control was a separate phoneme-only cache"""),

    ("4.9 does not promise a variant one contrast cannot have",
     """Each
contrast is run twice, over all 11 prompts and over the 7 phonemes alone.""",
     """Each
contrast is run over all 11 prompts and, where a positive prompt remains to
train on, over the 7 phonemes alone."""),

    ("5.1 does not undercount the decoders the null rests on",
     """on three corpora, under two
decoders, with and without subject-level alignment, and down to binary
contrasts.""",
     """on three corpora, under every decoder family we
tested, with and without subject-level alignment, and down to binary
contrasts."""),

    ("2.2 names the two re-analyses it compares against",
     """A 2026 benchmark of EEG foundation models reports 25.7–30.2%
within-subject on BCIC2020-3 and **chance for every model cross-subject**. A
2026 cross-dataset evaluation applying one nested cross-validation protocol
across seven public and two in-house corpora finds within-category
imagined-speech decoding "mostly at or near chance", with a best pairwise
balanced accuracy of 62.7% on BCIC2020-3.""",
     """Khanday et al. (2026) benchmark EEG foundation models and report 25.7–30.2%
within-subject on BCIC2020-3 and **chance for every model cross-subject**. A
2026 cross-dataset evaluation (Research Square rs-9694892), applying one nested
cross-validation protocol across seven public and two in-house corpora, finds
within-category imagined-speech decoding "mostly at or near chance", with a
best pairwise balanced accuracy of 62.7% on BCIC2020-3."""),
]

SUPPLEMENT = """
---

## Supplementary material

### S1. The run behind every reported cell

<!--table: paper_a_tableS1_content_full-->

### S2. Training-set size, not signal, orders the two protocols

Section 4.8 states that at a fixed injected effect the decoders order themselves
by parameter count, and that the cross-subject arm beats the within-subject arm
for the two larger models. The measurements behind that sentence are below. The
effect is identical in both arms by construction, so no difference between them
can be a difference in signal; what differs is the number of training rows,
about 179 per within-subject fold against about 2,012 per leave-one-subject-out
fold.

| decoder | parameters | within subject | cross-subject | difference | parameters per training row |
|---|---|---|---|---|---|
| band-power logistic regression | 512 | 0.9304 | 0.7715 | −0.159 | 2.9 |
| ShallowConvNet | 6,885 | 0.4590 | 0.7370 | +0.278 | 39 |
| EEGNet (F1 = 16, D = 4) | 17,188 | 0.2579 | 0.6618 | +0.404 | 96 |

*All cells are the same injected effect at k = 0.40, on the same arrays and the
same folds. The ordering is monotone in parameter count, and the inversion is
largest where parameters per training row is largest.*

### S3. Multi-condition training on ds003626

Section 4.8 states that adding the corpus's unused pronounced and visualized
recordings of the same four words, to two and a half times the training rows,
changes nothing. The arms are below. The test set remains inner-speech trials
only and the split is drawn on inner trials alone, so it is identical to the
baseline's. Extra trials were restricted to sessions already present in the
training fold: adding them from the held-out session would have supplied that
session's electrode placement and drift, and would have appeared as a clean
gain. Arms were run separately rather than pooled because Section 4.4
establishes that the pronounced condition is myogenic, so a gain would have had
to be attributable to a source; none arose to attribute.

| training set | rows per fold | multiplier | accuracy | vs baseline | subj ≥ thr | q |
|---|---|---|---|---|---|---|
| inner only | 149 | 1.00 | 0.2788 | reference | 2/10 | n/a |
| + pronounced | 224 | 1.50 | 0.2765 | −0.0023 | 2/10 | 1.000 |
| + visualized | 301 | 2.02 | 0.2672 | −0.0116 | 1/10 | 0.463 |
| + both | 376 | **2.52** | 0.2705 | −0.0083 | 0/10 | 0.648 |

*Every arm is nominally negative and none approaches significance on a paired
per-subject test.*

### S4. The phase family: negative control and validation

**Negative control.** Every cache is common-average referenced, which injects a
shared component into every channel and so manufactures zero-lag phase
agreement between electrodes that share nothing. The phase-locking value is
implemented solely as a negative control and is required to fail where the
lagged measures hold. On a pure zero-lag common source it reads 0.75 against
0.05 for imaginary coherency; under common-average referencing with one
high-amplitude channel it inflates by 0.48 while all three lagged measures move
slightly negative.

**Validation against injected ground truth.** A class-dependent inter-region
phase lag and a class-dependent coupling phase were injected into the real
recordings, with band power preserved in both cases.

| injected effect | connectivity | coupling | band power |
|---|---|---|---|
| none (uninjected substrate) | 4.86 | 2.48 | 0.90 |
| inter-region phase lag | **1785.83** | 2.48 | 0.90 |
| theta-to-beta coupling | 4.85 | **12.08** | 0.89 |

*Largest ANOVA F over classes for each feature family, band power included, over
the same region. Each family responds only to the effect built for it, and
neither effect is visible to band power, so a null from these two families is a
statement about the recordings rather than about the implementation.*
"""


def main(force: bool) -> int:
    if not SRC.exists():
        print(f"missing {SRC}", file=sys.stderr)
        return 1
    if OUT.exists() and not force:
        print(f"{OUT.relative_to(PROJECT_ROOT)} already exists. This script "
              f"seeds it once; Paper A is edited by hand afterwards. Use "
              f"--force only to discard those edits.", file=sys.stderr)
        return 1

    text = SRC.read_text(encoding="utf-8")
    original = text

    for label, old, new in EXACT:
        count = text.count(old)
        if count != 1:
            print(f"[{label}] expected 1 occurrence, found {count}",
                  file=sys.stderr)
            return 1
        text = text.replace(old, new, 1)
        print(f"  {label}")

    text, n_marker, n_caption = figures_to_markers(text)
    print(f"  figure list: {n_marker} embedded from the list, {n_caption} "
          f"already embedded inline and left as captions")

    # Splitting the content table into Tables 3 and 4 moves every later table
    # up by one, in the captions and in every citation, in ONE pass.
    def shift(m: re.Match) -> str:
        word, gap, first, joiner, second = m.groups()
        out = f"{word}{gap}{SHIFT.get(int(first), int(first))}"
        if joiner and second:
            out += f"{joiner}{SHIFT.get(int(second), int(second))}"
        return out

    text, n_tab = TABLE_REF.subn(shift, text)
    print(f"  table numbers: {n_tab} references and captions renumbered")

    # Figures shift for the same reason, and BEFORE the new Figure 1 is
    # inserted below: inserting first would renumber it along with the rest.
    def shift_fig(m: re.Match) -> str:
        word, gap, first, joiner, second = m.groups()
        out = f"{word}{gap}{FIG_SHIFT.get(int(first), int(first))}"
        if joiner and second:
            out += f"{joiner}{FIG_SHIFT.get(int(second), int(second))}"
        return out

    text, n_fignum = FIGURE_REF.subn(shift_fig, text)
    print(f"  figure numbers: {n_fignum} references and captions renumbered")

    # Applied after renumbering, so the numbers written here are Paper A's own
    # and are not shifted a second time.
    for label, old, new in POST_SHIFT:
        # Corrections carried back into the working draft (2026-09-15) arrive
        # already applied. Such an entry is skipped, but only when its corrected
        # text is demonstrably present, or for a deletion, when the deleted text
        # is demonstrably absent. A target missing for any other reason still
        # stops the build.
        if (new and new in text) or (not new and old not in text):
            print(f"  already in the draft: {label}")
            continue
        count = text.count(old)
        if count != 1:
            print(f"[{label}] expected 1 occurrence after renumbering, "
                  f"found {count}", file=sys.stderr)
            return 1
        text = text.replace(old, new, 1)
        print(f"  {label}")

    # Point every shared table at Paper A's renumbered copy. The originals stay
    # exactly as they are for the working draft.
    for name in COPIED_TABLES:
        marker = f"<!--table: {name}-->"
        if marker not in text:
            print(f"  marker for {name} not found", file=sys.stderr)
            return 1
        text = text.replace(marker, f"<!--table: paper_a_{name}-->")
    print(f"  table sources: {len(COPIED_TABLES)} repointed to Paper A copies")

    # The section symbol is correct typography but reads as noise to anyone who
    # does not know it. The sections are numbered, so the word works.
    text, n_sec = re.subn(r"§\s*(?=\d)", "Section ", text)
    print(f"  section references: {n_sec} rewritten")

    # Rewriting the symbol turns "§4.1 and §4.3" into "Section 4.1 and
    # Section 4.3", which reads as a translation. A pair is written as prose
    # writes it.
    text, n_pair = re.subn(
        r"\bSection (\d+(?:\.\d+)?)(\s+)and(\s+)Section (\d+(?:\.\d+)?)",
        r"Sections \1\2and\3\4", text)
    print(f"  paired section references: {n_pair} rewritten")

    # The draft's header (title, byline, affiliation, and the provenance note
    # just removed) becomes a submission title page. Everything from the first
    # horizontal rule onward is the paper itself.
    body = text[text.index("---"):]
    text = TITLE_PAGE + "\n" + body.rstrip("\n") + "\n"

    # The length is a hard requirement, so it is asserted rather than trusted.
    # Editing the replacement text above without recounting fails here instead
    # of reaching a submission over the limit.
    abstract = text[text.index("## Abstract") + len("## Abstract"):
                    text.index("## 1. Introduction")]
    n_words = len(re.findall(r"\S+", abstract))
    if n_words != 245:
        print(f"abstract is {n_words} words, expected 245", file=sys.stderr)
        return 1
    print(f"  abstract: {n_words} words")

    leftovers = re.findall(r"[\w/]+\.(?:py|md|json)\b|result_logs|figures/",
                           text)
    if leftovers:
        print(f"\nWARNING: repository references remain: "
              f"{sorted(set(leftovers))}", file=sys.stderr)
    if "§" in text:
        print(f"\nWARNING: {text.count('§')} section symbols remain",
              file=sys.stderr)

    OUT.write_text(text, encoding="utf-8")
    supplement = SUPP_TITLE_PAGE + SUPPLEMENT.replace(
        "## Supplementary material\n\n", "", 1)
    OUT_SUPP.write_text(supplement, encoding="utf-8")
    print(f"wrote {OUT_SUPP.relative_to(PROJECT_ROOT)} "
          f"({len(supplement.splitlines())} lines)")
    if SRC.read_text(encoding="utf-8") != original:
        print("SOURCE CHANGED: MANUSCRIPT.md must never be written by this "
              "script", file=sys.stderr)
        return 1
    print(f"\nwrote {OUT.relative_to(PROJECT_ROOT)} "
          f"({len(text.splitlines())} lines)")
    print("MANUSCRIPT.md untouched")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true",
                   help="overwrite an existing PAPER_A.md, discarding edits")
    raise SystemExit(main(p.parse_args().force))
