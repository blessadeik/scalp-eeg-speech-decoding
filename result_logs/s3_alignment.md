# S3 — does subject-level alignment rescue cross-subject decoding?

**VERDICT: NO. The cross-subject null survives alignment.**

Zero of 18 cells clear their per-subject significance threshold. Zero survive
Benjamini-Hochberg across the family (best adjusted p = 0.311). The lifts that do
appear land inside the range this project predicted *before* running.

---

## Why this was run

The project's headline is a cross-subject null, replicated on three corpora and
corroborated by the field's 2026 benchmarks — and until now it had been asserted
**without ever applying the standard method for defeating it**. `RESCUE_PLAN_v2` §3.1
calls Euclidean Alignment (He & Wu 2020, IEEE TBME 67(2):399–410) "the largest single
omission". A null claimed without running the technique designed to break it is not
defensible, and it is the first question a reviewer asks.

`src/preprocessing/alignment.py` now implements EA (transductive and inductive at
K = 10/20/40) and Riemannian alignment (Zanini et al. 2018). Both are fitted **per
subject from that subject's own trials, with no shared reference matrix**, and are
**label-free** — `fit` takes no `y` at all, so invariant 3 cannot be violated by
accident. Every run records `alignment_mode` and `uses_target_unlabelled`.

## The prediction, recorded before the run

`RESCUE_PLAN_v2` §3.1: 5–10 points cross-subject **where signal exists**.
§7: 2–5 points on our 4-class tasks, **staying below threshold**.

## The grid — LOSO, band-power (S16's calibrated decoder), 8–30 Hz

| dataset | align | acc | lift | thr | ≥thr | Wilcoxon p |
|---|---|---|---|---|---|---|
| bcic2020 | none | 0.2080 | — | 0.235 | 3/15 | 0.096 |
| bcic2020 | ea_transductive | 0.2013 | −0.0067 | 0.235 | 1/15 | 0.413 |
| bcic2020 | ea_inductive10 | 0.2063 | −0.0017 | 0.235 | 2/15 | 0.213 |
| bcic2020 | ea_inductive20 | 0.2122 | +0.0042 | 0.235 | 3/15 | 0.063 |
| bcic2020 | ea_inductive40 | 0.2055 | −0.0025 | 0.235 | 2/15 | 0.253 |
| bcic2020 | ra | 0.2052 | −0.0028 | 0.235 | 2/15 | 0.366 |
| inner_speech | none | 0.2453 | — | 0.305 | 0/10 | 0.705 |
| inner_speech | ea_transductive | 0.2539 | +0.0086 | 0.305 | 0/10 | 0.237 |
| inner_speech | ea_inductive10 | 0.2402 | −0.0052 | 0.305 | 0/10 | 0.852 |
| inner_speech | ea_inductive20 | 0.2440 | −0.0014 | 0.305 | 0/10 | 0.742 |
| inner_speech | ea_inductive40 | 0.2490 | +0.0037 | 0.305 | 0/10 | 0.453 |
| inner_speech | ra | 0.2462 | +0.0008 | 0.305 | 0/10 | 0.824 |
| karaone | none | 0.2390 | — | 0.367 | 0/14 | 0.736 |
| **karaone** | **ea_transductive** | **0.2780** | **+0.0390** | 0.367 | 2/14 | **0.045** |
| karaone | ea_inductive10 | 0.2771 | +0.0381 | 0.367 | 1/14 | 0.069 |
| karaone | ea_inductive20 | 0.2631 | +0.0241 | 0.367 | 1/14 | 0.266 |
| karaone | ea_inductive40 | 0.2753 | +0.0363 | 0.367 | 1/14 | 0.049 |
| karaone | ra | 0.2771 | +0.0381 | 0.367 | 2/14 | 0.104 |

**FDR across the 18-cell family: 0 survive.** The five cells with uncorrected p < 0.10
all adjust to p ≈ 0.31.

**The prediction held.** KaraOne gained 2.4–3.9 points and stayed below threshold —
exactly §7's 2–5 points. ds003626 gained ≤0.9. BCIC2020-3 gained nothing.

## The one cell worth a second look, and why it deflates

KaraOne is the only dataset where alignment does anything consistent: **every** variant
lifts it, EA and RA alike, by +2.4 to +3.9 points.

**But the unaligned baseline was 0.2390 against a chance of 0.250 — it was 0.011 BELOW
chance.** So the aligned cell sits 0.028 *above* chance, not 0.039 of new signal, and it
is still 0.089 below its own per-subject threshold of 0.367 with 2 of 14 subjects
clearing. Much of the apparent gain is regression toward chance from a below-chance
starting point. That has to be said plainly, because "+3.9 points from alignment" would
otherwise read as a result.

### The band split, run anyway

The design point added to S3 for this project's circumstances: **if a cell lifts
cross-subject accuracy, band-split it before believing it** — alignment whitens spatial
covariance, which is exactly the operation that could make every subject's broadband
articulatory EMG line up. The cell did not trip the automatic gate (it never reaches
threshold), but it is the largest lift in the grid and this project has been caught three
times by not asking.

| band | acc | p |
|---|---|---|
| 1–4 Hz | 0.2554 | 0.469 |
| 4–8 Hz | 0.2601 | 0.413 |
| 8–13 Hz | 0.2711 | 0.136 |
| 13–20 Hz | 0.2571 | 0.430 |
| **20–30 Hz** | **0.2735** | 0.079 |
| 30–45 Hz | 0.2551 | 0.486 |

**It peaks at 20–30 Hz and is weakest at 30–45 Hz.** That is the mu/beta shape — the
*opposite* of the myogenic profile S18 found on BCIC2020-3, where accuracy climbed
monotonically to a peak at 62–100 Hz.

So whatever small cross-subject structure alignment exposes on KaraOne is **not**
muscular in signature. That is the first thing in this project pointing the other way.
It is also small, below chance-corrected threshold, non-significant after FDR, and
present in only 2 of 14 subjects — a hint for follow-up, not a finding.

## What this does to the headline

**It strengthens the null rather than weakening it.** The cross-subject claim can now be
stated as: word identity does not transfer across subjects **even after the standard
subject-alignment methods are applied, in both transductive and deployable inductive
forms, on three corpora**. That is a materially stronger claim than the one the project
could make yesterday, and it closes the most obvious reviewer objection.

## Limits

- **Band-power only.** EEGNet at F1=16/D=4 is wired for `--align` in `scripts/train.py`
  but not yet run across the grid; S16 gives it a LOSO detection floor of 2.16 µV against
  band-power's 0.52 µV, so it is the less sensitive instrument here, but the comparison
  belongs in the record.
- **8–30 Hz only** for the main grid. Alignment could in principle help a band outside the
  mu/beta plateau; only the KaraOne winner was split.
- **`ra` is the Riemannian *re-centring* only** — not S9's full rebuild (spatial reduction
  plus filter bank plus re-centring), which `RESCUE_PLAN_v2` §3.3 argues is what the
  classical comparator actually needs. A null here is not a null for S9.

## Verification performed

- **`--align none` is a byte-exact no-op**: `align_by_subject` returns the input array
  *itself*, and the unaligned LOSO cell reproduces logged run
  `20260820_135952` to 10 decimal places with identical per-fold split hashes.
- **The identity assertion**: post-alignment mean covariance within 1e-3 of identity in
  Frobenius norm for EA, and the *Riemannian* mean within 1e-3 for RA (asserting the
  Euclidean mean there would be a silent misreading of what RA does).
  `tests/test_alignment.py`, 13 tests.
- Alignment fitted per subject independently — asserted by aligning two subjects jointly
  and checking it equals aligning each alone.

## Provenance

`scripts/alignment_ablation.py` → `result_logs/alignment_ablation_cells.json` (24 cells:
18 main + 6 band-split). Seed 42, `OMP_NUM_THREADS=4`, LOSO throughout.
KaraOne uses `--channels scalp` with re-referencing, per J2.