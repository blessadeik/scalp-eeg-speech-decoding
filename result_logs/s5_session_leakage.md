# S5 — the honest within-subject ceiling, and the generalization gap

**Session and drift leakage inflates the within-subject ceiling by +0.0162 on average**
across 6 corpus × feature-set cells, and by up to **+0.0402** (KaraOne imagined, filterbank_full: 0.2985 → 0.2583).

Every within-subject number in this project before now was a stratified
5-fold over a subject's POOLED trials. For ds003626 that pools three
sessions, so trials sharing electrode placement, impedance and drift sit
on both sides of the split. For the single-session corpora it still lets
a decoder collect *which part of the session is this* as accuracy.

All three protocols below were run in ONE pass on the SAME features, so
the gaps are internally consistent rather than assembled from historical
runs with different feature sets.

**The honest protocol is NOT the same on every corpus, and the tables
never conflate them.** What the `session` axis means differs, and the
label on each row says which control it actually is:

- **BCIC2020-3** — three separate runs, which are also the competition's 300/50/50 train/val/test split — NOT three recording days. Honest ceiling: leave-one-block-out, leave-one-run-out.
- **ds003626 inner** — three genuine recording sessions per subject. Honest ceiling: LOSSO (leave-one-session-out).
- **KaraOne imagined** — a single session per subject. Honest ceiling: leave-one-block-out.

A block split cuts contiguous runs of `trial_index`, i.e. acquisition
order. It controls within-session **drift** — impedance, arousal,
fatigue, slow DC offset — but **not electrode placement**, which is
fixed within a session. It is therefore a weaker control than holding
out a whole session, and is never labelled LOSSO.

**BCIC2020-3 carries both**, because its three "sessions" are the
competition's 300/50/50 train/val/test partition. Holding one out is
a real recording discontinuity, but the fold supplying 300 of the
400 test trials trains on only 100 while the other two train on 350,
so that figure is pessimistic in a specific way. The balanced block
split is reported beside it, not instead of it — and the two agree
to within 0.0195 on the full filter bank, which is the
reassurance that neither is an artifact of how the fold was cut.

## filterbank_full

| corpus | 5-fold (optimistic) | honest ceiling | leakage | LOSO | honest − LOSO | chance | thr |
|---|---|---|---|---|---|---|---|
| BCIC2020-3 | 0.3273 (14/15) | **0.2952** (14/15) *leave-one-run-out* | **+0.0322** | 0.2063 | +0.0888 | 0.200 | 0.235 |
| ds003626 inner | 0.2595 (2/10) | **0.2788** (2/10) *LOSSO (leave-one-session-out)* | **-0.0193** | 0.2582 | +0.0207 | 0.250 | 0.303 |
| KaraOne imagined | 0.2985 (3/14) | **0.2583** (1/14) *leave-one-block-out* | **+0.0402** | 0.2643 | -0.0060 | 0.250 | 0.374 |

## plateau_8_30

| corpus | 5-fold (optimistic) | honest ceiling | leakage | LOSO | honest − LOSO | chance | thr |
|---|---|---|---|---|---|---|---|
| BCIC2020-3 | 0.2980 (13/15) | **0.2683** (13/15) *leave-one-run-out* | **+0.0297** | 0.2080 | +0.0603 | 0.200 | 0.235 |
| ds003626 inner | 0.2537 (1/10) | **0.2513** (0/10) *LOSSO (leave-one-session-out)* | **+0.0024** | 0.2453 | +0.0060 | 0.250 | 0.303 |
| KaraOne imagined | 0.2622 (2/14) | **0.2500** (2/14) *leave-one-block-out* | **+0.0122** | 0.2390 | +0.0110 | 0.250 | 0.374 |

Cell format: accuracy (subjects ≥ their own threshold). The threshold is
the exact binomial at the number of trials behind the **per-subject**
figure, not per fold — a block holds only a fraction of a subject's
trials, and using the per-fold n would understate every subject count.

## What this does to the generalization gap

The gap this project has been reporting is *5-fold − LOSO*. The honest
gap is *honest ceiling − LOSO*, and it is smaller:

| corpus | feature set | old gap (5-fold − LOSO) | honest gap | overstated by |
|---|---|---|---|---|
| BCIC2020-3 | filterbank_full | +0.1210 | +0.0888 | **+0.0322** |
| BCIC2020-3 | plateau_8_30 | +0.0900 | +0.0603 | **+0.0297** |
| ds003626 inner | filterbank_full | +0.0013 | +0.0207 | **-0.0193** |
| ds003626 inner | plateau_8_30 | +0.0084 | +0.0060 | **+0.0024** |
| KaraOne imagined | filterbank_full | +0.0342 | -0.0060 | **+0.0402** |
| KaraOne imagined | plateau_8_30 | +0.0232 | +0.0110 | **+0.0122** |

## Ordering sanity — what S2B Gate 7 will read

Gate 7 asserts `within-subject > LOSO`. With a session-leaky
within-subject number that assertion partly tests the leak rather than
the ordering, which is why this stage had to run first.

| corpus | feature set | honest ceiling > LOSO? | margin |
|---|---|---|---|
| BCIC2020-3 | filterbank_full | yes | +0.0888 |
| BCIC2020-3 | plateau_8_30 | yes | +0.0603 |
| ds003626 inner | filterbank_full | yes | +0.0207 |
| ds003626 inner | plateau_8_30 | yes | +0.0060 |
| KaraOne imagined | filterbank_full | **NO** | -0.0060 |
| KaraOne imagined | plateau_8_30 | yes | +0.0110 |

**1 cell(s) INVERT** — the cross-subject number
meets or exceeds the honest within-subject one. PROTOCOL.md lists
`LOSO >= within-subject` as a RELATIONAL tripwire, the strongest
class, because it would mean other people's data tells the model
more about a subject than that subject's own data does. Before
reading it as a defect, note the benign explanation available here:
both cells are at chance, and two numbers drawn from the same null
order arbitrarily. The tripwire is meaningful when the within-subject
cell is genuinely above chance; where both are at chance it is not.
Cells affected:

- KaraOne imagined, filterbank_full: honest 0.2583 vs LOSO 0.2643

## Shuffle controls

All 20 of 20 cells carry an empirical null: 14 cell(s) at 50 draws, 6 cell(s) at 200 draws.

**No null mean is above chance anywhere.** The pipeline does not
manufacture signal from permuted labels under any protocol here.

6 cell(s) were re-tested at 200 draws after
flagging at 50. That re-test is why the mixed draw counts above
exist, and it is recorded rather than smoothed over.

**The documented protocol asymmetry reproduces.** Within-subject nulls sit -0.0117 from chance
across 14 cells; LOSO nulls sit +0.0000 across 6. `src/eval/shuffle_control.py`
explains why: permuting a subject's labels and then training on
that same subject's other folds trains on actively misleading
labels, so the null falls below chance. Use the binomial
threshold and the group test to ask "is this above chance",
not the empirical p.

## Limits

- **Only ds003626 inner has a true
  session-level control** — a hold-out across cap re-application.
  BCIC2020-3, KaraOne imagined additionally or exclusively use a block split,
  which controls drift but not electrode placement, so those ceilings
  remain slightly optimistic.
- **Band-power only.** EEGNet is not run here; S16 measured its LOSO
  detection floor at 2.16 µV against band-power's 0.54 µV, so it is the
  less sensitive instrument, but the comparison belongs in the record.
- **Three blocks, not swept.** `--n_blocks` is a free parameter fixed at
  3 a priori; more blocks means more training data per fold but a
  smaller, higher-threshold test block.

## Provenance

`scripts/losso_ceiling.py` → `result_logs/s5_ceiling_cells.json` (20 cells, 1880 s). Seed 42, `OMP_NUM_THREADS=4`, `n_blocks=3`. Rendered by `scripts/make_losso_report.py`.
