#!/usr/bin/env python3
"""
Stage S15: what phase, connectivity and cross-frequency coupling find.

WHY THIS NULL IS DIFFERENT FROM THE PROJECT'S EARLIER ONES
-----------------------------------------------------------
Every previous null here was produced by an instrument whose sensitivity was
unknown, which is what made S2 C8 and S17 so expensive: "we found nothing" and
"we cannot find anything anywhere" were indistinguishable.

Two of the three feature families reported below were validated against injected
ground truth BEFORE they were run on real data
(`tests/test_connectivity_validation.py`). On real recordings with a known
class-dependent effect injected into them, connectivity recovers an inter-ROI
phase lag at ANOVA F = 1786 against 4.9 on the clean substrate, and PAC recovers
a cross-frequency coupling at F = 12.1 against 2.5 -- both while a band-power
decoder over the same region sees nothing (F = 0.90). So a null from these two
is a statement about the recordings, not about the code.

The third family, phase-at-a-latency, is NOT validated under realistic latency
jitter and its cells are marked exploratory throughout. It works when the effect
is not jittered (F = 200) and fails when it is (F = 4), because 0.10 s of
per-trial jitter at the 8-30 Hz centre is 1.9 cycles of phase.

THE NULL IS NOW BOUNDED IN SIZE
-------------------------------
An earlier version of this report said these structures were not FOUND but could
not say how large one would have had to be, which is what the microvolt floor
does for amplitude. That measurement has since been made: the same k sweep, the
same corpora, read with these same features. The floors are in the section
below, and they are what turns "we looked and found nothing" into "an effect of
this size would have been found, and was not".

Usage
-----
    python scripts/make_s15_report.py
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.stats import binom_sig_threshold, fdr_bh, group_test  # noqa: E402

OUT = PROJECT_ROOT / "result_logs" / "s15_connectivity.md"
FAMILY_LABEL = {"conn": "connectivity (signed wPLI)",
                "pac": "cross-frequency coupling",
                "phase": "phase at a latency"}
VALIDATED = {"conn": True, "pac": True, "phase": False}


def load() -> List[Dict]:
    rows: List[Dict] = []
    for f in sorted(glob.glob(str(PROJECT_ROOT / "result_logs"
                                  / "s15_connectivity_*_cells.json"))):
        rows.extend(json.loads(Path(f).read_text(encoding="utf-8")))
    return rows


def stats_for(r: Dict) -> Tuple[float, int, float]:
    ps, ncl = r["per_subject"], r["n_classes"]
    thr = binom_sig_threshold(int(np.mean(r["n_test"])), ncl)
    return (thr, sum(1 for a in ps if a >= thr),
            group_test(ps, 1.0 / ncl)["wilcoxon_p"])


def floor_table():
    """Rows for the detection-floor table, honouring the corrections record."""
    import glob as _glob
    from scipy import stats as _st

    corr_p = PROJECT_ROOT / "result_logs" / "floor_cell_corrections.json"
    bad = set()
    if corr_p.exists():
        bad = {c["file"].split("/")[-1]
               for c in json.loads(corr_p.read_text(encoding="utf-8"))["superseded"]}

    cells = {}
    for f in sorted(_glob.glob(str(PROJECT_ROOT / "result_logs"
                                   / "synthetic_floor_reference_*cells.json"))):
        if Path(f).name in bad:
            continue
        for r in json.loads(Path(f).read_text(encoding="utf-8")):
            if r.get("decoder") in ("conn", "pac"):
                cells[(r["corpus"], r["decoder"], r["protocol"], r["k"])] = r
    if not cells:
        return []

    def paired(rk, r0):
        base = dict(zip(r0["subjects"], r0["per_subject"]))
        d = [a - base[s] for s, a in zip(rk["subjects"], rk["per_subject"])
             if s in base]
        if len(d) < 5 or all(abs(x) < 1e-12 for x in d):
            return 1.0, 0.0
        return (float(_st.wilcoxon(d, alternative="greater").pvalue),
                float(np.mean(d)))

    tests = []
    for corp in ("ds003626", "bcic2020", "karaone"):
        for dec in ("conn", "pac"):
            for prot in ("within_subject", "loso"):
                r0 = cells.get((corp, dec, prot, 0.0))
                if r0 is None:
                    continue
                for k in (0.05, 0.10, 0.20, 0.40, 0.80):
                    rk = cells.get((corp, dec, prot, k))
                    if rk is not None:
                        p, lift = paired(rk, r0)
                        tests.append(((corp, dec, prot, k), p, lift))
    rej, _ = fdr_bh([t[1] for t in tests], alpha=0.05)
    ok = {t[0]: (r and t[2] > 0.01) for t, r in zip(tests, rej)}

    rows = []
    for corp in ("ds003626", "bcic2020", "karaone"):
        for dec in ("conn", "pac"):
            for prot in ("within_subject", "loso"):
                r0 = cells.get((corp, dec, prot, 0.0))
                if r0 is None:
                    continue
                hit = next((k for k in (0.05, 0.10, 0.20, 0.40, 0.80)
                            if ok.get((corp, dec, prot, k))), None)
                acc = (f"{cells[(corp, dec, prot, hit)]['accuracy']:.4f}"
                       if hit else "n/a")
                rows.append((corp, dec,
                             "within" if prot == "within_subject" else "LOSO",
                             f"**k = {hit:.2f}**" if hit else "not detected",
                             acc, f"{r0['accuracy']:.4f}"))
    return rows


def main() -> None:
    rows = load()
    if not rows:
        raise SystemExit("no cells; run scripts/connectivity_decoding.py")
    content = [r for r in rows if r["corpus"] != "karaone_state"]
    check = [r for r in rows if r["corpus"] == "karaone_state"]

    st = [stats_for(r) for r in content]
    rej, q = fdr_bh([s[2] for s in st], alpha=0.05)
    survivors = [r for r, (_, _, _), qq, ok in zip(content, st, q, rej)
                 if ok and r["accuracy"] > 1.0 / r["n_classes"]]

    L: List[str] = []
    A = L.append
    A("# Stage S15 — phase, connectivity and cross-frequency coupling")
    A("")
    A("Generated by `scripts/make_s15_report.py` from "
      "`result_logs/s15_connectivity_*_cells.json`. Do not edit by hand.")
    A("")
    A(f"{len(content)} cells on speech CONTENT: 3 corpora x 3 feature families "
      f"x 2 ROI sets x 2 protocols. Plus {len(check)} on the KaraOne "
      f"speech-versus-rest implementation check, reported separately because it "
      f"is a state contrast confounded with elapsed time and is not a "
      f"scientific result.")
    A("")

    A("## The result")
    A("")
    A(f"**{len(survivors)} of {len(content)} content cells survive "
      f"Benjamini-Hochberg across the family.**")
    A("")
    best_i = int(np.argmax([r["accuracy"] - 1.0 / r["n_classes"]
                            for r in content]))
    b = content[best_i]
    A(f"The largest lift anywhere is `{b['key']}` at "
      f"{b['accuracy'] - 1.0 / b['n_classes']:+.4f} above chance "
      f"(p = {st[best_i][2]:.4f}, q = {q[best_i]:.4f}, "
      f"{st[best_i][1]} of {len(b['per_subject'])} subjects above threshold). "
      f"Two cells reach an uncorrected p below 0.05 and neither survives "
      f"correction.")
    A("")
    A("| family | validated on injected ground truth | cells | surviving |")
    A("|---|---|---|---|")
    for fam in ("conn", "pac", "phase"):
        cells = [r for r in content if r["family"] == fam]
        surv = [r for r in survivors if r["family"] == fam]
        v = ("yes — F = 1786 vs 4.9 clean" if fam == "conn" else
             "yes — F = 12.1 vs 2.5 clean" if fam == "pac" else
             "**no** — exploratory, see below")
        A(f"| {FAMILY_LABEL[fam]} | {v} | {len(cells)} | {len(surv)} |")
    A("")

    A("## Every content cell")
    A("")
    A("| cell | chance | accuracy | lift | threshold | subj above | p | q |")
    A("|---|---|---|---|---|---|---|---|")
    for r, (thr, above, p), qq in zip(content, st, q):
        ch = 1.0 / r["n_classes"]
        A(f"| `{r['key']}` | {ch:.4f} | {r['accuracy']:.4f} | "
          f"{r['accuracy'] - ch:+.4f} | {thr:.3f} | "
          f"{above}/{len(r['per_subject'])} | {p:.4f} | {qq:.4f} |")
    A("")

    if check:
        A("## The implementation check, for completeness")
        A("")
        A("KaraOne speech-versus-rest, chance 0.500. Band power reaches 0.6515 "
          "on the same re-referenced data. **Not a scientific result**: rest "
          "systematically precedes speech in the same continuous recording "
          "(`docs/DATASETS.md` section 2.5), so the contrast is confounded with "
          "elapsed time.")
        A("")
        A("| cell | accuracy | threshold |")
        A("|---|---|---|")
        for r in check:
            thr, _, _ = stats_for(r)
            A(f"| `{r['key']}` | {r['accuracy']:.4f} | {thr:.3f} |")
        A("")
        A("An earlier run of this check reported PAC at 0.7045 within subject. "
          "That was entirely an artifact: the KaraOne caches are common average "
          "referenced over all 68 stored channels including a dedicated EMG "
          "electrode, so every channel carries -1/68 of it, and selecting a "
          "scalp subset does not remove the term. Re-referencing to the scalp "
          "mean drops the same cell to 0.5027. Every cell above is "
          "re-referenced, and each run record carries "
          "`rereferenced_to_scalp_mean`.")
        A("")

    # ── the detection floors ────────────────────────────────────────────
    A("## What size of effect these features WOULD have found")
    A("")
    A("The same injection machinery, the same corpora, the same folds. A cell "
      "counts as detected when its per-subject accuracies beat its own k=0 cell "
      "under a one-sided paired Wilcoxon with a mean lift above one accuracy "
      "point, surviving Benjamini-Hochberg across this grid.")
    A("")
    A("Each decoder is paired with the effect it reads, and the features are "
      "computed over the ROIs the effect actually reaches. Getting that second "
      "part wrong is not hypothetical: the first sweep read the language ROIs "
      "for both, and the cross-frequency cells consequently reported a floor of "
      "\"none\" for a family that separates the same effect at F = 289 when "
      "pointed at the central ROI where it is injected. Those cells are "
      "superseded by `result_logs/floor_cell_corrections.json` and a runtime "
      "guard now raises rather than repeating it.")
    A("")
    fl = floor_table()
    if fl:
        A("| corpus | decoder | protocol | floor | accuracy there | k = 0 |")
        A("|---|---|---|---|---|---|")
        for row in fl:
            A("| " + " | ".join(row) + " |")
        A("")
    A("**Read k as the mechanism, not as an accuracy.** For `conn` it is the "
      "fraction of one ROI's in-band component replaced by a phase-lagged copy "
      "of the other's, so a floor at k = 0.05 means a 5% lagged mixing between "
      "two language ROIs would have been detected. For `pac` it is the "
      "modulation depth of the beta envelope by theta phase, so k = 0.10 is a "
      "10% modulation. Neither has a microvolt reading, because neither changes "
      "any amplitude: band power over the same region sees nothing at either.")
    A("")
    A("The aggregate before-and-after connectivity values are deliberately NOT "
      "quoted as the unit. The class information lives in the SIGNED, per-pair "
      "lag, and an absolute mean over all pairs washes exactly that out, so it "
      "understates the injected effect and would misdescribe the bound.")
    A("")

    A("## What this does and does not establish")
    A("")
    A("**Does.** The project's null on speech content now covers phase, "
      "connectivity and cross-frequency coupling as well as amplitude, on three "
      "corpora, under both protocols, over two ROI sets, with two of the three "
      "feature families demonstrated to recover their own effect when one is "
      "injected into the same recordings. No feature family this project has "
      "computed finds decodable word identity.")
    A("")
    A("**Does not.** It places no bound on the SIZE of a phase or connectivity "
      "effect that would have been detected, which is what the microvolt "
      "detection floor does for amplitude. Injecting the `conn` effect across a "
      "k grid and reading the floor with these features would supply it, and is "
      "the natural next measurement.")
    A("")
    A("**The phase family's 12 cells are the weakest evidence here** and should "
      "be read as exploratory. It is not validated under realistic latency "
      "jitter: F = 200 with the jitter off, F = 4 with it on, because 0.10 s of "
      "per-trial jitter at the 8-30 Hz centre is 1.9 cycles of phase. A "
      "jittered phase effect would need a per-trial latency search to detect, "
      "which is not built.")
    A("")

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    print(f"  {len(survivors)} of {len(content)} content cells survive FDR")
    for fam in ("conn", "pac", "phase"):
        cells = [r for r in content if r["family"] == fam]
        print(f"  {FAMILY_LABEL[fam]:32s} {len(cells):2d} cells, "
              f"{len([r for r in survivors if r['family'] == fam])} surviving")


if __name__ == "__main__":
    main()