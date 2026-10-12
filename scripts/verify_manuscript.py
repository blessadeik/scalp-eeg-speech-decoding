#!/usr/bin/env python3
"""
Check every number the manuscript states against the JSON that produced it.

WHY A SCRIPT RATHER THAN A READ-THROUGH
----------------------------------------
A manuscript assembled over many sessions accumulates numbers that were correct
when written and silently stopped being correct when a stage was re-run. Two
have already been caught by hand in this project: a table reporting the
optimistic 5-fold protocol beside a section reporting the honest one, and a
third-decimal difference between two valid aggregations of the same
predictions. Reading for that is unreliable; comparing strings to source data
is not.

Each check names a claim in the prose, the file that is authoritative for it,
and the tolerance. A claim with no authoritative source is reported as
UNSOURCED rather than passed, because "I could not check it" and "it is right"
are different states.

    python scripts/verify_manuscript.py
    python scripts/verify_manuscript.py --source docs/PAPER_A.md

For Paper A the number and content checks run over the article and its separate
supplement together, since numbers moved to the supplement must still match
their sources; structural checks run over the article alone; and a block of
Journal of Neural Engineering requirements is added.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

MS = PROJECT_ROOT / "docs" / "MANUSCRIPT.md"
RL = PROJECT_ROOT / "result_logs"


def load(name: str) -> Optional[Dict]:
    p = RL / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def cells(d: Optional[Dict]) -> List[Dict]:
    return (d or {}).get("cells", [])


def pick(rows: List[Dict], **kw) -> Optional[Dict]:
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


MINUS = chr(0x2212)


def norm(t: str) -> str:
    """
    Fold U+2212 MINUS SIGN onto the ASCII hyphen for comparison only.

    The manuscript uses a real minus sign, which is typographically
    correct and which Python's "{:+.4f}" does not produce, so a naive
    substring test reports a MISMATCH on a number that is right. The
    manuscript text is left untouched; only the comparison is folded.
    """
    return t.replace(MINUS, "-")


class Report:
    def __init__(self, text: str):
        self.text = text
        self.rows: List[Dict] = []

    def num(self, claim: str, value: Any, source: str, fmt: str = "{:.4f}",
            tol: float = 5e-5):
        """Assert a formatted number appears in the manuscript."""
        if value is None:
            self.rows.append({"claim": claim, "status": "UNSOURCED",
                              "detail": f"no value in {source}"})
            return
        s = fmt.format(value)
        ok = s in norm(self.text)
        alt = ""
        if not ok:
            # find near-misses so a drifted number is diagnosed, not just failed
            got = re.findall(r"\d\.\d{3,4}", norm(self.text))
            near = sorted({g for g in got
                           if abs(float(g) - float(value)) < 0.02},
                          key=lambda g: abs(float(g) - float(value)))
            alt = f"; nearest in text: {near[:3]}" if near else ""
        self.rows.append({"claim": claim, "status": "OK" if ok else "MISMATCH",
                          "detail": f"expected {s} from {source}{alt}"})

    def literal(self, claim: str, needle: str, source: str):
        self.rows.append({
            "claim": claim,
            "status": "OK" if norm(needle) in norm(self.text)
            else "MISMATCH",
            "detail": f"expected '{needle}' from {source}"})

    def check(self, claim: str, ok: bool, detail: str):
        self.rows.append({"claim": claim, "status": "OK" if ok else "MISMATCH",
                          "detail": detail})

    def emit(self) -> int:
        bad = [r for r in self.rows if r["status"] != "OK"]
        w = max(len(r["claim"]) for r in self.rows)
        for r in self.rows:
            mark = {"OK": "  ok  ", "MISMATCH": " FAIL ",
                    "UNSOURCED": " ???? "}[r["status"]]
            print(f"{mark} {r['claim']:<{w}}  {r['detail']}")
        print(f"\n{len(self.rows) - len(bad)}/{len(self.rows)} checks pass")
        for r in bad:
            print(f"  {r['status']}: {r['claim']} -- {r['detail']}")
        return 1 if bad else 0


def main(source: Path = MS) -> int:
    main_text = source.read_text(encoding="utf-8")
    paper_a = source.name == "PAPER_A.md"
    supp_path = source.with_name("PAPER_A_SUPPLEMENT.md")
    supplement = (supp_path.read_text(encoding="utf-8")
                  if paper_a and supp_path.exists() else "")
    # Numbers and content claims are checked over the article plus its
    # supplement; structure (figures, tables, cross-references) over the
    # article alone.
    text = main_text + ("\n" + supplement if supplement else "")
    R = Report(text)

    # ── S7 transfer matrix ──────────────────────────────────────────────────
    tm = cells(load("transfer_matrix_cells.json"))
    total = sum(c["off_total"] for c in tm)
    surv = sum(c["off_survive_fdr"] for c in tm)
    R.check("S7: 482 ordered pairs", f"**{total} ordered subject pairs**"
            in text or f"{total} ordered" in text,
            f"sum of off_total = {total}")
    R.check("S7: none survives FDR", surv == 0 and "not one survives"
            in text.lower(), f"sum of off_survive_fdr = {surv}")
    for c in tm:
        nm = {"bcic2020": "BCIC2020-3", "inner_speech": "ds003626 inner",
              "karaone": "KaraOne"}[c["corpus"]]
        R.num(f"S7 {nm}: pair transfer", c["off_diagonal_mean"],
              "transfer_matrix_cells.json")
        R.num(f"S7 {nm}: RSA r", c["rsa"]["mean_r"],
              "transfer_matrix_cells.json", fmt="{:+.4f}")

    # ── S10 sliding window ──────────────────────────────────────────────────
    sw = cells(load("sliding_window_cells.json"))
    for c in sw:
        R.num(f"S10 {c['corpus']}: peak", c["peak_accuracy"],
              "sliding_window_cells.json")
    b = pick(sw, corpus="bcic2020")
    if b:
        sig = [q for q in b["clusters"] if q.get("significant")]
        R.check("S10 bcic: whole-epoch cluster",
                bool(sig) and "entire epoch" in text,
                f"{len(sig)} surviving cluster(s)")

    # ── Route B time controls (4.6) ─────────────────────────────────────────
    rb = cells(load("route_b_time_controls.json"))
    for c in rb:
        lab = c["contrast"] + ("" if c["drift_arm"] == "none"
                               else f" [{c['drift_arm']}]")
        R.num(f"4.6 {lab}", c["accuracy"], "route_b_time_controls.json")

    # ── S6B prompt holdout (4.9) ────────────────────────────────────────────
    ph = cells(load("prompt_holdout_cells.json"))
    for c in ph:
        R.num(f"4.9 {c['task']}/{c['variant']}/{c['form']}", c["accuracy"],
              "prompt_holdout_cells.json")
    iy = pick(ph, task="karaone_iy", variant="all_prompts", form="a")
    if iy:
        R.num("4.9 iy q-value", iy.get("q_value"),
              "prompt_holdout_cells.json")
        R.check("4.9: exactly one cell survives",
                sum(1 for c in ph if c.get("survives_fdr")) == 1,
                f"{sum(1 for c in ph if c.get('survives_fdr'))} survive")

    # ── S11 multi-condition (4.8, the fifth elimination) ────────────────────
    mc = cells(load("multicondition_cells.json"))
    for c in mc:
        R.num(f"4.8 S11 arm '{c['arm']}'", c["accuracy"],
              "multicondition_cells.json")
    if mc:
        base = pick(mc, arm="none")
        best = max(mc, key=lambda c: c["accuracy"])
        R.check("4.8 S11: no arm beats the baseline",
                best["arm"] == "none",
                f"best arm is '{best['arm']}' at {best['accuracy']:.4f}")
        R.check("4.8 S11: the multiplier is stated",
                "two and a half times" in text.lower(),
                f"max multiplier {max(c['row_multiplier'] for c in mc):.2f}x")

    # ── shuffle controls (3.5) ──────────────────────────────────────────────
    sc = cells(load("shuffle_controls.json"))
    for c in sc:
        R.num(f"3.5 {c['target']}: null mean", c["null_mean"],
              "shuffle_controls.json")
        R.num(f"3.5 {c['target']}: null p95", c["null_p95"],
              "shuffle_controls.json")
    R.check("3.5: all controls pass",
            all(c["verdict"] == "OK" for c in sc) and len(sc) == 4,
            f"{sum(1 for c in sc if c['verdict'] == 'OK')}/{len(sc)} OK")

    # ── ladder + riemann counts quoted in the abstract ──────────────────────
    lad = cells(load("ladder_cells.json"))
    rie = cells(load("riemann_cells.json"))
    n_red = len([c for c in lad if c["rung"] != "R0_baseline"])
    # These claims moved from the abstract to §4.8 and §6 when the abstract was
    # cut from 892 words to journal length, and the prose spells the counts out
    # ("twenty dimensionality reductions", "none of 23"). The check accepts
    # either form, document-wide, rather than demanding a numeral in a
    # particular section.
    WORDS = {20: "twenty", 23: "twenty-three", 0: "none"}
    flat = " ".join(text.split())

    def states(n: int, phrase: str) -> bool:
        return (f"{n} {phrase}" in flat
                or f"{WORDS.get(n, n)} {phrase}" in flat)

    R.check(f"{n_red} dimensionality reductions stated",
            states(n_red, "dimensionality reductions"),
            f"ladder has {n_red} non-baseline rungs")
    R.check(f"no Riemannian config beats band power ({len(rie)} tested)",
            (f"0 of {len(rie)} Riemannian" in flat
             or f"none of {len(rie)} Riemannian" in flat),
            f"riemann_cells has {len(rie)} cells")

    # ── figures exist and postdate their data ───────────────────────────────
    figs = re.findall(r"`(figures/[\w.\-]+\.png)`", text)
    for stem in re.findall(r"<!--\s*figure:\s*([\w.\-]+?)\s*\|", main_text):
        figs.append("figures/" + (stem if "." in stem else stem + ".png"))
    R.check("figures: all referenced files exist",
            all((PROJECT_ROOT / f).exists() for f in figs),
            f"{len(figs)} referenced, "
            f"{sum(1 for f in figs if (PROJECT_ROOT / f).exists())} present")
    # Staleness is per FIGURE against ITS OWN data source. An earlier version
    # compared every figure to the newest cells file in the project and flagged
    # the S10 figure as stale when it postdates the S10 data by 17 hours and
    # simply predates unrelated later work.
    FIG_SRC = {
        "fig_s7_transfer_matrix.png": "transfer_matrix_cells.json",
        "fig_s10_sliding_window.png": "sliding_window_cells.json",
        "fig_per_word_confusion.png": "per_word_cells.json",
        "fig_per_word_pairwise.png": "per_word_cells.json",
        "fig_pairwise_battery.png": "pairwise_cells.json",
    }
    stale = []
    for fig, src in FIG_SRC.items():
        f, d = PROJECT_ROOT / "figures" / fig, RL / src
        if f.exists() and d.exists() and f.stat().st_mtime < d.stat().st_mtime:
            stale.append(fig)
    R.check("figures: each postdates its own data source", not stale,
            f"stale: {stale}" if stale else
            f"{len([f for f in FIG_SRC if (PROJECT_ROOT / 'figures' / f).exists()])} checked")

    # ── internal consistency ────────────────────────────────────────────────
    # Every figure and table must be cited where it belongs, not only listed
    # at the end. Stripping the CSV filenames from the prose removed the table
    # NUMBERS with them, so six tables were inlined and never named.
    if "## Figures" in main_text:
        fig_list = main_text[main_text.index("## Figures"):main_text.index("## Tables")]
        uncited = [i for i in range(1, 10)
                   if main_text.count(f"Figure {i}") <= fig_list.count(f"Figure {i}")]
        R.check("every figure is cited in the text", not uncited,
                f"only in the end list: {uncited}" if uncited else "9 figures")
    else:
        # Paper A has no end list; each figure sits at its first citation, so a
        # figure counts as cited when "Figure N" occurs beyond its own caption.
        numbers = sorted({int(n) for n in re.findall(r"\*\*Figure (\d+)\.\*\*", main_text)})
        uncited = [i for i in numbers
                   if len(re.findall(rf"\bFigures? {i}\b", main_text))
                   <= len(re.findall(rf"\*\*Figure {i}\.\*\*", main_text))]
        R.check("every figure is cited in the text", not uncited,
                f"caption only: {uncited}" if uncited else f"{len(numbers)} figures")
    # Phase 3.6: EEGNet must be described as the comparator, with the measured
    # sensitivity gap that justifies it. If someone promotes it back to primary
    # without the number, the null it produces is uncalibrated again.
    R.check("EEGNet is the comparator, not the primary instrument",
            "comparator and not the primary instrument" in text,
            "section 3.4 must say so explicitly")
    R.check("EEGNet's within-subject floor is quoted against band power's",
            "4.31" in text and "0.27 µV for band power" in text,
            "the >4.31 uV vs 0.27 uV gap is what demotes it")

    # Phase 3.7: the inversion is a tripwire in our own protocol, so the text
    # must say why it is not leakage wherever it appears.
    inv = "LOSO exceeding within-subject is a leakage tripwire"
    R.check("the LOSO-beats-within inversion is explained, not just reported",
            inv in text and "neither leakage nor signal" in text,
            "section 4.8 must address the tripwire it trips")
    R.check("the inversion's parameter ordering is given",
            all(v in text for v in ("512", "6,885", "17,188")),
            "the three parameter counts are the evidence")

    # Phase 1 item 1.11 fixed listed-but-UNCITED references. Adding a citation
    # can create the inverse, and did: Song et al. (2023) was cited in section
    # 5.4 before it was listed. Both directions are checked now.
    _refs = re.search(r"^## References\n(.*?)(?=^## |\Z)", main_text, re.M | re.S)
    if _refs:
        # Match on the LAST capitalised token of the surname. "van den Berg" is
        # listed with its lowercase particle and cited without one, so a
        # first-token match reports it missing when it is present.
        def _key(name):
            caps = [w for w in name.replace("-", " ").split()
                    if w[:1].isupper()]
            return caps[-1] if caps else name

        _listed = {_key(m) for m in
                   re.findall(r"^- ([^,]+),", _refs.group(1), re.M)}
        _body = main_text[:_refs.start()]
        _cited = {_key(m) for m in re.findall(
            r"((?:[a-z]+ )*[A-Z][A-Za-z'\u2019-]+) et al\.? \(?(?:19|20)\d{2}",
            _body)}
        _cited |= {_key(m) for m in re.findall(
            r"\(((?:[a-z]+ )*[A-Z][A-Za-z'\u2019-]+) (?:19|20)\d{2}", _body)}
        _missing = sorted(_cited - _listed)
        R.check("every cited author appears in the reference list",
                not _missing,
                f"cited but not listed: {_missing}" if _missing
                else f"{len(_cited)} surnames cited, all listed")

    # Referee items 1.19, 1.20 and 1.21 all land as COLUMNS in Table 3. A
    # regenerated table that quietly loses them would still verify against
    # every other check here, so they are named.
    _mdir = PROJECT_ROOT / "result_logs" / "manuscript"
    # Paper A splits those columns across Tables 3 and 4 so they fit the page.
    _t3s = ([_mdir / "paper_a_table3_content.md", _mdir / "paper_a_table4_content.md"]
            if paper_a else [_mdir / "table2_content.md"])
    if all(p.exists() for p in _t3s):
        _hdr = "\n".join(p.read_text(encoding="utf-8") for p in _t3s)
        _want = ["balanced acc.", "macro-F1", "perm. p", "target data used?"]
        _lost = [c for c in _want if c not in _hdr]
        R.check("Table 3 carries the balanced-accuracy, macro-F1, permutation "
                "and target-data columns", not _lost,
                f"missing: {_lost}" if _lost else "all four present")

    # §5.4: ShallowFBCSPNet within subject on BCIC2020-3 against band power.
    # Every number is read from the two run JSONs or recomputed from their
    # folds, so the paragraph cannot outlive a re-run of either.
    _sh_p = RL / "runs" / "20260910_142644_shallowfbcsp_bcic2020_leave-one-block-out.json"
    _bp_p = RL / "runs" / "20260821_145857_bandpower_lr_bcic2020_leave-one-block-out.json"
    if _sh_p.exists() and _bp_p.exists():
        from src.eval import stats as _stats
        sh = json.loads(_sh_p.read_text(encoding="utf-8"))
        bp = json.loads(_bp_p.read_text(encoding="utf-8"))
        src_sh = _sh_p.name
        sc5 = sh["shuffle_control"]
        R.num("5.4 ShallowFBCSPNet BCIC within: accuracy", sh["accuracy"], src_sh)
        R.num("5.4 ShallowFBCSPNet BCIC within: macro-F1", sh["macro_f1"], src_sh)
        R.num("5.4 ShallowFBCSPNet BCIC within: null mean", sc5["null_mean"], src_sh)
        R.num("5.4 ShallowFBCSPNet BCIC within: null maximum", sc5["null_max"], src_sh)
        R.check("5.4 ShallowFBCSPNet BCIC within: control passes, no draw reaches it",
                sc5["verdict"] == "OK" and sc5["null_max"] < sc5["observed"]
                and f"{sc5['n_shuffle']} draws rather than 200" in flat,
                f"{sc5['n_shuffle']} draws, verdict {sc5['verdict']}")
        ps5 = sh["per_subject_accuracy"]
        thr5 = _stats.binom_sig_threshold(sh["n_test"] // len(ps5), sh["n_classes"])
        above5 = sum(a >= thr5 for a in ps5)
        R.check("5.4 ShallowFBCSPNet BCIC within: subjects above threshold",
                f"{above5} of {len(ps5)} subjects at or above their threshold "
                f"of {thr5:.3f}" in flat, f"{above5}/{len(ps5)} at {thr5:.3f}")
        g5 = _stats.group_test(ps5, sh["chance"])
        R.num("5.4 ShallowFBCSPNet BCIC within: Wilcoxon p", g5["wilcoxon_p"], src_sh)
        R.check("5.4 ShallowFBCSPNet BCIC within: 95% CI",
                f"{g5['ci95_lo']:.4f} to {g5['ci95_hi']:.4f}" in flat,
                f"{g5['ci95_lo']:.4f} to {g5['ci95_hi']:.4f}")
        # Paired on identical test trials: band power's block folds pooled per
        # subject, weighted by test size.
        acc, n = {}, {}
        for f in bp["folds"]:
            k = f["fold_id"].split("/")[0]
            acc[k] = acc.get(k, 0.0) + f["accuracy"] * f["n_test"]
            n[k] = n.get(k, 0) + f["n_test"]
        d5 = [acc[f["fold_id"]] / n[f["fold_id"]] - f["accuracy"]
              for f in sh["folds"]]
        R.num("5.4 band power minus ShallowFBCSPNet, per subject", sum(d5) / len(d5),
              f"{_bp_p.name} and {src_sh}")
        R.check("5.4 band power higher in k of n subjects",
                f"higher in {sum(x > 0 for x in d5)} of {len(d5)} subjects" in flat,
                f"{sum(x > 0 for x in d5)}/{len(d5)}")
        R.num("5.4 paired sign-flip p", _stats.sign_flip_permutation(d5, 0.0)["p"],
              "recomputed from both runs")
        ni5 = sum(f["n_inner_folds"] for f in sh["folds"])
        rows_sh = round(sum(f["n_train"] for f in sh["folds"]) / ni5)
        rows_bp = round(sum(f["n_train"] for f in bp["folds"]) / len(bp["folds"]))
        R.check("5.4 training rows per fold are stated for both decoders",
                f"about {rows_sh} rows per fold, where band power trains on "
                f"about {rows_bp}" in flat, f"{rows_sh} vs {rows_bp}")

    # Paper A: 16 after splitting the content table, less the one moved to S3.
    n_tables = 15 if paper_a else 13
    untabled = [i for i in range(1, n_tables + 1)
                if not re.search(rf"\bTables? {i}\b", main_text)]
    R.check(f"all {n_tables} tables are numbered and named", not untabled,
            f"never named: {untabled}" if untabled else f"{n_tables} tables")
    # Numbering must follow document order: a table appearing after another
    # must carry a higher number. Tables appeared 1, 2, 5, 3, 4, 6 before this.
    seen = []
    for m in re.finditer(r"\*\*Table (\d+)\.\*\*|Table (\d+) "
                         r"(?:summarises|reports|gives)", main_text):
        seen.append(int(m.group(1) or m.group(2)))
    R.check("table numbers ascend in document order",
            seen == sorted(seen), f"order found: {seen}")

    # The count of eliminations is stated in five places and drifted once.
    R.check("elimination count is consistent",
            "four candidate" not in text and "four explanations" not in text
            and "four eliminations:" not in text,
            "no stale 'four' where 'five' is meant")

    R.check("no PENDING markers", "PENDING" not in text, "")
    R.check("no em dashes", chr(0x2014) not in main_text, "")
    # Typographic consistency: negatives should use one character throughout.
    ascii_neg = len(re.findall(r"(?<![\w-])-\d", text))
    R.check("negatives use one minus character",
            ascii_neg == 0 and text.count(MINUS) > 0,
            f"{text.count(MINUS)} U+2212, {ascii_neg} ASCII-hyphen negatives")
    secs = re.findall(r"^### (\d+\.\d+) ", main_text, re.M)
    # The draft writes "§4.4"; Paper A writes "Section 4.4" and, for a pair,
    # "Sections 4.1 and 4.3".
    refs = set(re.findall(r"§(\d+\.\d+)", main_text))
    refs |= set(re.findall(r"\bSections? (\d+\.\d+)", main_text))
    refs |= set(re.findall(r"\bSections \d+\.\d+ and (\d+\.\d+)", main_text))
    missing = sorted(refs - set(secs))
    R.check("every cross-reference resolves", not missing,
            f"dangling: {missing}" if missing else f"{len(refs)} refs, "
            f"{len(secs)} sections")
    R.check("section numbers are unique and ordered",
            secs == sorted(set(secs), key=lambda s: [int(x) for x in
                                                     s.split(".")]),
            f"{secs}")

    if paper_a:
        jne_checks(R, main_text, supplement)
    return R.emit()


def jne_checks(R: "Report", main_text: str, supplement: str) -> None:
    """Journal of Neural Engineering requirements that apply to Paper A."""
    def words(s: str) -> int:
        return len(re.findall(r"\S+", s))

    body = main_text[:main_text.index("## References")]
    prose = re.sub(r"<!--.*?-->", "", re.sub(r"^\|.*$", "", body, flags=re.M),
                   flags=re.S)
    n = words(prose)
    R.check("JNE: a Paper runs to 12,000 words or fewer", n <= 12000,
            f"{n} words of prose")
    abstract = main_text[main_text.index("## Abstract") + 11:
                         main_text.index("## 1. Introduction")]
    na = words(abstract)
    R.check("JNE: abstract 300 words or fewer, at the author's 245",
            na <= 300 and na == 245, f"{na} words")
    R.check("JNE: abstract refers to no figure or table",
            not re.search(r"\b(Figure|Table)s? \d", abstract), "")
    conclusion = main_text.index("## 6. Conclusion")
    R.check("JNE: figures embedded in the text, none collected at the end",
            "<!--figure:" not in main_text[conclusion:]
            and "## Figures" not in main_text, "")
    order = re.findall(r"^## (Acknowledgements|Ethical statement|Data availability|"
                       r"Code availability|References)", main_text, re.M)
    R.check("JNE: back matter in IOP order",
            order == ["Acknowledgements", "Ethical statement", "Data availability",
                      "Code availability", "References"], f"{order}")
    R.check("JNE: funding stated in the acknowledgements",
            "no specific grant from any funding agency" in main_text, "")
    R.check("JNE: supplement is a separate file, not appended",
            bool(supplement) and "## Supplementary material" not in main_text
            and "### S1." not in main_text, "docs/PAPER_A_SUPPLEMENT.md")
    heads = set(re.findall(r"^### (S\d+)\.", supplement, re.M))
    wanted = {a or b for a, b in
              re.findall(r"supplementary section (S\d+)|\((S\d+)\)", main_text)}
    R.check("JNE: every supplementary pointer resolves", wanted <= heads,
            f"pointers {sorted(wanted)}, sections {sorted(heads)}")
    R.check("JNE: no section symbols or repository paths",
            "§" not in main_text
            and not re.findall(r"[\w/]+\.(?:py|md|json)\b", main_text), "")
    pdf = PROJECT_ROOT / "figures" / "fig_methodology_protocol.pdf"
    width_mm = 0.0
    if pdf.exists():
        box = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)",
                        pdf.read_bytes())
        width_mm = float(box.group(1)) / 72 * 25.4 if box else 0.0
    R.check("JNE: Figure 1 exported as vector PDF at double-column width",
            abs(width_mm - 150) < 1.5, f"{width_mm:.1f} mm wide")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(MS),
                    help="document to check; defaults to the working draft")
    src = Path(ap.parse_args().source)
    raise SystemExit(main(src if src.is_absolute() else PROJECT_ROOT / src))
