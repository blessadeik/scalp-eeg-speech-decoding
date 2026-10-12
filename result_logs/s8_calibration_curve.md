# S8 — the calibration-cost curve

**The question this answers.** Zero-calibration subject independence is
the hardest clinical requirement there is, and this project's three
corpora say it is not achievable for word content. But that is not the
question a clinic asks. The question is: *how many labelled trials must
a new user give us before the decoder becomes usable?*

**11 cell(s) reach their own moving threshold in a
majority of subjects.** Listed in full below.

## Read the threshold column first

Calibration trials come **out of the target subject's test set**, so the
test set shrinks as n grows and the exact-binomial significance
threshold **rises**. A curve drawn against the n=0 threshold shows
accuracy climbing past a bar that is climbing faster. Every table below
recomputes the threshold per subject per n, and the figure draws it as
the moving curve it is.

On BCIC2020-3 (5 phrases), for instance, the threshold moves 0.235 -> 0.239 -> 0.241 -> 0.246 as n goes 0 -> 8 -> 16 -> 32,
because n_test falls 400 -> 360 -> 320 -> 240.

## What the grid could reach, and why it stops

| corpus | smallest class per subject | n cap | grid run | dropped |
|---|---|---|---|---|
| BCIC2020-3 (5 phrases) | 80 | 40 | [0, 8, 16, 32] | [64] |
| ds003626 inner (4 words) | 45 | 22 | [0, 4, 8, 16] | [32] |
| KaraOne imagined (4 words) | 12 | 6 | [0, 3, 6] | [9] |

`n` may never exceed half a class's trials: the remainder is the test
set, and a test set that small makes the recomputed threshold uselessly
high. KaraOne is the binding case — 12 trials per class per subject caps
calibration at 6, and even there n=6 leaves 25 test trials against a
0.448 threshold.

## filterbank_full

**BCIC2020-3 (5 phrases)** — chance 0.200

| n per class | draw | strategy | accuracy | thr (moves) | subj ≥ thr | n_test | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| 0 *(= plain LOSO)* | random | pooled | 0.2028 | 0.235 | 0/15 | 400 | 0.2543 |
| 0 *(= plain LOSO)* | prefix | pooled | 0.2028 | 0.235 | 0/15 | 400 | 0.2543 |
| 8 | random | pooled | 0.2171 | 0.239 | 4/15 | 360 | 0.0151 |
| 8 | random | target_only | 0.2549 | 0.239 | 12/15 | 360 | 0.0000 |
| 8 | prefix | pooled | 0.2113 | 0.239 | 4/15 | 360 | 0.0582 |
| 8 | prefix | target_only | 0.2602 | 0.239 | 14/15 | 360 | 0.0003 |
| 16 | random | pooled | 0.2250 | 0.241 | 7/15 | 320 | 0.0023 |
| 16 | random | target_only | 0.2756 | 0.241 | 14/15 | 320 | 0.0003 |
| 16 | prefix | pooled | 0.2240 | 0.241 | 7/15 | 320 | 0.0073 |
| 16 | prefix | target_only | 0.2719 | 0.241 | 13/15 | 320 | 0.0003 |
| 32 | random | pooled | 0.2366 | 0.246 | 6/15 | 240 | 0.0006 |
| 32 | random | target_only | 0.2959 | 0.246 | 14/15 | 240 | 0.0000 |
| 32 | prefix | pooled | 0.2397 | 0.246 | 7/15 | 240 | 0.0027 |
| 32 | prefix | target_only | 0.2950 | 0.246 | 15/15 | 240 | 0.0003 |

**ds003626 inner (4 words)** — chance 0.250

| n per class | draw | strategy | accuracy | thr (moves) | subj ≥ thr | n_test | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| 0 *(= plain LOSO)* | random | pooled | 0.2579 | 0.303 | 0/10 | 223 | 0.0664 |
| 0 *(= plain LOSO)* | prefix | pooled | 0.2579 | 0.303 | 0/10 | 223 | 0.0664 |
| 4 | random | pooled | 0.2539 | 0.306 | 0/10 | 207 | 0.3477 |
| 4 | random | target_only | 0.2454 | 0.306 | 0/10 | 207 | 0.9033 |
| 4 | prefix | pooled | 0.2578 | 0.306 | 1/10 | 207 | 0.4131 |
| 4 | prefix | target_only | 0.2567 | 0.306 | 0/10 | 207 | 0.1807 |
| 8 | random | pooled | 0.2559 | 0.306 | 0/10 | 191 | 0.2783 |
| 8 | random | target_only | 0.2506 | 0.306 | 0/10 | 191 | 0.6523 |
| 8 | prefix | pooled | 0.2614 | 0.306 | 1/10 | 191 | 0.1318 |
| 8 | prefix | target_only | 0.2514 | 0.306 | 0/10 | 191 | 0.4551 |
| 16 | random | pooled | 0.2508 | 0.315 | 0/10 | 159 | 0.4229 |
| 16 | random | target_only | 0.2483 | 0.315 | 0/10 | 159 | 0.8389 |
| 16 | prefix | pooled | 0.2668 | 0.315 | 0/10 | 159 | 0.0625 |
| 16 | prefix | target_only | 0.2339 | 0.315 | 0/10 | 159 | 0.9697 |

**KaraOne imagined (4 words)** — chance 0.250

| n per class | draw | strategy | accuracy | thr (moves) | subj ≥ thr | n_test | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| 0 *(= plain LOSO)* | random | pooled | 0.2685 | 0.374 | 0/14 | 49 | 0.0600 |
| 0 *(= plain LOSO)* | prefix | pooled | 0.2685 | 0.374 | 0/14 | 49 | 0.0600 |
| 3 | random | pooled | 0.2505 | 0.387 | 0/14 | 37 | 0.3887 |
| 3 | random | target_only | 0.2795 | 0.387 | 0/14 | 37 | 0.0023 |
| 3 | prefix | pooled | 0.2321 | 0.387 | 0/14 | 37 | 0.8942 |
| 6 | random | pooled | 0.2543 | 0.448 | 0/14 | 25 | 0.4130 |
| 6 | random | target_only | 0.2856 | 0.448 | 0/14 | 25 | 0.0101 |
| 6 | prefix | pooled | 0.2272 | 0.448 | 0/14 | 25 | 0.6957 |

## plateau_8_30

**BCIC2020-3 (5 phrases)** — chance 0.200

| n per class | draw | strategy | accuracy | thr (moves) | subj ≥ thr | n_test | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| 0 *(= plain LOSO)* | random | pooled | 0.2032 | 0.235 | 2/15 | 400 | 0.3882 |
| 0 *(= plain LOSO)* | prefix | pooled | 0.2032 | 0.235 | 2/15 | 400 | 0.3882 |
| 8 | random | pooled | 0.2091 | 0.239 | 2/15 | 360 | 0.1384 |
| 8 | random | target_only | 0.2365 | 0.239 | 9/15 | 360 | 0.0004 |
| 8 | prefix | pooled | 0.2126 | 0.239 | 2/15 | 360 | 0.0619 |
| 8 | prefix | target_only | 0.2294 | 0.239 | 7/15 | 360 | 0.0026 |
| 16 | random | pooled | 0.2130 | 0.241 | 2/15 | 320 | 0.0469 |
| 16 | random | target_only | 0.2563 | 0.241 | 10/15 | 320 | 0.0004 |
| 16 | prefix | pooled | 0.2150 | 0.241 | 3/15 | 320 | 0.0345 |
| 16 | prefix | target_only | 0.2487 | 0.241 | 11/15 | 320 | 0.0006 |
| 32 | random | pooled | 0.2221 | 0.246 | 4/15 | 240 | 0.0042 |
| 32 | random | target_only | 0.2714 | 0.246 | 12/15 | 240 | 0.0001 |
| 32 | prefix | pooled | 0.2189 | 0.246 | 4/15 | 240 | 0.0480 |
| 32 | prefix | target_only | 0.2628 | 0.246 | 11/15 | 240 | 0.0007 |

**ds003626 inner (4 words)** — chance 0.250

| n per class | draw | strategy | accuracy | thr (moves) | subj ≥ thr | n_test | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| 0 *(= plain LOSO)* | random | pooled | 0.2640 | 0.303 | 1/10 | 223 | 0.0371 |
| 0 *(= plain LOSO)* | prefix | pooled | 0.2640 | 0.303 | 1/10 | 223 | 0.0371 |
| 4 | random | pooled | 0.2470 | 0.306 | 0/10 | 207 | 0.6875 |
| 4 | random | target_only | 0.2472 | 0.306 | 0/10 | 207 | 0.7217 |
| 4 | prefix | pooled | 0.2559 | 0.306 | 0/10 | 207 | 0.3145 |
| 4 | prefix | target_only | 0.2654 | 0.306 | 0/10 | 207 | 0.0195 |
| 8 | random | pooled | 0.2435 | 0.306 | 0/10 | 191 | 0.8389 |
| 8 | random | target_only | 0.2472 | 0.306 | 0/10 | 191 | 0.7842 |
| 8 | prefix | pooled | 0.2405 | 0.306 | 0/10 | 191 | 0.7578 |
| 8 | prefix | target_only | 0.2471 | 0.306 | 0/10 | 191 | 0.6562 |
| 16 | random | pooled | 0.2391 | 0.315 | 0/10 | 159 | 0.9033 |
| 16 | random | target_only | 0.2439 | 0.315 | 0/10 | 159 | 0.7217 |
| 16 | prefix | pooled | 0.2308 | 0.315 | 0/10 | 159 | 0.9492 |
| 16 | prefix | target_only | 0.2657 | 0.315 | 0/10 | 159 | 0.0645 |

**KaraOne imagined (4 words)** — chance 0.250

| n per class | draw | strategy | accuracy | thr (moves) | subj ≥ thr | n_test | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| 0 *(= plain LOSO)* | random | pooled | 0.2604 | 0.374 | 0/14 | 49 | 0.2965 |
| 0 *(= plain LOSO)* | prefix | pooled | 0.2604 | 0.374 | 0/14 | 49 | 0.2965 |
| 3 | random | pooled | 0.2468 | 0.387 | 1/14 | 37 | 0.6196 |
| 3 | random | target_only | 0.2627 | 0.387 | 0/14 | 37 | 0.0664 |
| 3 | prefix | pooled | 0.2579 | 0.387 | 1/14 | 37 | 0.4749 |
| 3 | prefix | target_only | 0.2768 | 0.387 | 1/14 | 37 | 0.1034 |
| 6 | random | pooled | 0.2614 | 0.448 | 0/14 | 25 | 0.3416 |
| 6 | random | target_only | 0.2669 | 0.448 | 0/14 | 25 | 0.1102 |
| 6 | prefix | pooled | 0.2649 | 0.448 | 0/14 | 25 | 0.2367 |
| 6 | prefix | target_only | 0.2917 | 0.448 | 1/14 | 25 | 0.0628 |

## How optimistic is a random calibration draw?

`random` samples the user's calibration trials from **anywhere** in
their session, so calibration and test are interleaved in time. That
measures a *within-subject learning curve*. `prefix` takes the
**first** n of each class in acquisition order and tests on
everything after — which is what a clinic actually does, and the
only mode whose number supports a deployment claim.

They differ by however much within-session drift the corpus carries.
S5 measured 0.013–0.032 of drift leakage on BCIC2020-3 alone, so the
gap below is not a rounding detail.

| corpus | feature set | strategy | n | random | prefix | prefix − random |
|---|---|---|---|---|---|---|
| BCIC2020-3 (5 phrases) | filterbank_full | pooled | 8 | 0.2171 | 0.2113 | **-0.0058** |
| BCIC2020-3 (5 phrases) | filterbank_full | pooled | 16 | 0.2250 | 0.2240 | **-0.0011** |
| BCIC2020-3 (5 phrases) | filterbank_full | pooled | 32 | 0.2366 | 0.2397 | **+0.0031** |
| BCIC2020-3 (5 phrases) | filterbank_full | target_only | 8 | 0.2549 | 0.2602 | **+0.0053** |
| BCIC2020-3 (5 phrases) | filterbank_full | target_only | 16 | 0.2756 | 0.2719 | **-0.0038** |
| BCIC2020-3 (5 phrases) | filterbank_full | target_only | 32 | 0.2959 | 0.2950 | **-0.0009** |
| BCIC2020-3 (5 phrases) | plateau_8_30 | pooled | 8 | 0.2091 | 0.2126 | **+0.0035** |
| BCIC2020-3 (5 phrases) | plateau_8_30 | pooled | 16 | 0.2130 | 0.2150 | **+0.0020** |
| BCIC2020-3 (5 phrases) | plateau_8_30 | pooled | 32 | 0.2221 | 0.2189 | **-0.0032** |
| BCIC2020-3 (5 phrases) | plateau_8_30 | target_only | 8 | 0.2365 | 0.2294 | **-0.0070** |
| BCIC2020-3 (5 phrases) | plateau_8_30 | target_only | 16 | 0.2563 | 0.2487 | **-0.0075** |
| BCIC2020-3 (5 phrases) | plateau_8_30 | target_only | 32 | 0.2714 | 0.2628 | **-0.0086** |
| ds003626 inner (4 words) | filterbank_full | pooled | 4 | 0.2539 | 0.2578 | **+0.0039** |
| ds003626 inner (4 words) | filterbank_full | pooled | 8 | 0.2559 | 0.2614 | **+0.0056** |
| ds003626 inner (4 words) | filterbank_full | pooled | 16 | 0.2508 | 0.2668 | **+0.0160** |
| ds003626 inner (4 words) | filterbank_full | target_only | 4 | 0.2454 | 0.2567 | **+0.0113** |
| ds003626 inner (4 words) | filterbank_full | target_only | 8 | 0.2506 | 0.2514 | **+0.0008** |
| ds003626 inner (4 words) | filterbank_full | target_only | 16 | 0.2483 | 0.2339 | **-0.0144** |
| ds003626 inner (4 words) | plateau_8_30 | pooled | 4 | 0.2470 | 0.2559 | **+0.0089** |
| ds003626 inner (4 words) | plateau_8_30 | pooled | 8 | 0.2435 | 0.2405 | **-0.0030** |
| ds003626 inner (4 words) | plateau_8_30 | pooled | 16 | 0.2391 | 0.2308 | **-0.0083** |
| ds003626 inner (4 words) | plateau_8_30 | target_only | 4 | 0.2472 | 0.2654 | **+0.0182** |
| ds003626 inner (4 words) | plateau_8_30 | target_only | 8 | 0.2472 | 0.2471 | **-0.0001** |
| ds003626 inner (4 words) | plateau_8_30 | target_only | 16 | 0.2439 | 0.2657 | **+0.0219** |
| KaraOne imagined (4 words) | filterbank_full | pooled | 3 | 0.2505 | 0.2321 | **-0.0184** |
| KaraOne imagined (4 words) | filterbank_full | pooled | 6 | 0.2543 | 0.2272 | **-0.0271** |
| KaraOne imagined (4 words) | plateau_8_30 | pooled | 3 | 0.2468 | 0.2579 | **+0.0111** |
| KaraOne imagined (4 words) | plateau_8_30 | pooled | 6 | 0.2614 | 0.2649 | **+0.0035** |
| KaraOne imagined (4 words) | plateau_8_30 | target_only | 3 | 0.2627 | 0.2768 | **+0.0141** |
| KaraOne imagined (4 words) | plateau_8_30 | target_only | 6 | 0.2669 | 0.2917 | **+0.0248** |

**The prefix curve is lower in 14 of 30 comparisons, by +0.0015 on average.**

The two modes agree, so within-session drift is not
inflating the calibration curve on these corpora. That is a
useful negative: it means the random-draw numbers can be
read as deployment numbers here.

## Does other people's data help — and was the first answer fair?

The first pass compared only the NAIVE pooled fit against `target_only`
and found pooling losing badly. That comparison was not fair to pooling,
because the source pool outnumbers the target's calibration trials by
27:1 to 35:1 — so a single fit over both is, to a good approximation,
the LOSO fit with a rounding error attached.

Two standard corrections were then added. `pooled_weighted` up-weights
the target's trials so their total mass equals the source's;
`pooled_scaled` z-scores every subject by its own statistics (the target
using its calibration trials only, so this stays inductive) instead of
letting a scaler fitted on ~97% source data standardise the target.

### The ladder, at each corpus's largest n

| corpus | feature set | draw | n | pooled | pooled_weighted | pooled_scaled | pooled_weighted_scaled | target_only |
|---|---|---|---|---|---|---|---|---|
| BCIC2020-3 (5 phrases) | filterbank_full | random | 32 | 0.2366 (6/15) | 0.2904 (14/15) | 0.2356 (4/15) | 0.2848 (13/15) | 0.2959 (14/15) |
| BCIC2020-3 (5 phrases) | filterbank_full | prefix | 32 | 0.2397 (7/15) | 0.2883 (13/15) | 0.2381 (8/15) | 0.2886 (13/15) | 0.2950 (15/15) |
| BCIC2020-3 (5 phrases) | plateau_8_30 | random | 32 | 0.2221 (4/15) | 0.2649 (11/15) | 0.2189 (3/15) | 0.2672 (12/15) | 0.2714 (12/15) |
| BCIC2020-3 (5 phrases) | plateau_8_30 | prefix | 32 | 0.2189 (4/15) | 0.2669 (11/15) | 0.2108 (3/15) | 0.2761 (11/15) | 0.2628 (11/15) |
| ds003626 inner (4 words) | filterbank_full | random | 16 | 0.2508 (0/10) | 0.2481 (0/10) | 0.2535 (0/10) | 0.2502 (0/10) | 0.2483 (0/10) |
| ds003626 inner (4 words) | filterbank_full | prefix | 16 | 0.2668 (0/10) | 0.2642 (0/10) | 0.2653 (1/10) | 0.2543 (0/10) | 0.2339 (0/10) |
| ds003626 inner (4 words) | plateau_8_30 | random | 16 | 0.2391 (0/10) | 0.2403 (0/10) | 0.2323 (0/10) | 0.2418 (0/10) | 0.2439 (0/10) |
| ds003626 inner (4 words) | plateau_8_30 | prefix | 16 | 0.2308 (0/10) | 0.2533 (0/10) | 0.2282 (0/10) | 0.2454 (0/10) | 0.2657 (0/10) |
| KaraOne imagined (4 words) | filterbank_full | random | 6 | 0.2543 (0/14) | 0.2814 (0/14) | 0.2782 (0/14) | 0.2942 (0/14) | 0.2856 (0/14) |
| KaraOne imagined (4 words) | plateau_8_30 | random | 6 | 0.2614 (0/14) | 0.2821 (0/14) | 0.2636 (0/14) | 0.2751 (0/14) | 0.2669 (0/14) |
| KaraOne imagined (4 words) | plateau_8_30 | prefix | 6 | 0.2649 (0/14) | 0.2956 (1/14) | 0.2629 (0/14) | 0.3056 (3/14) | 0.2917 (1/14) |

**The weighting correction works: it improves the pooled fit in 9 of 11 cells,**
by +0.0264 on average and up to +0.0538. The dilution diagnosis was
right and the fix is real.

**Per-subject scaling on its own does much less** — +0.0002 on average. Combining the two
adds +0.0007 beyond weighting alone, so
essentially all of the recoverable loss was dilution rather
than mis-standardisation.

### The question that actually matters: best pooled vs. target only

A comparison is only INFORMATIVE where at least one arm actually
clears its own per-subject threshold in a majority of subjects. Where
both are at chance the ordering is arbitrary — two draws from the same
null — and counting those cells would let noise decide the verdict.
The column marks which is which, and the verdict below is computed on
the informative ones only.

| corpus | feature set | draw | n | best pooled variant | target_only | best − target | informative |
|---|---|---|---|---|---|---|---|
| BCIC2020-3 (5 phrases) | filterbank_full | random | 32 | 0.2904 *pooled_weighted* (14/15) | 0.2959 (14/15) | **-0.0056** | yes |
| BCIC2020-3 (5 phrases) | filterbank_full | prefix | 32 | 0.2886 *pooled_weighted_scaled* (13/15) | 0.2950 (15/15) | **-0.0064** | yes |
| BCIC2020-3 (5 phrases) | plateau_8_30 | random | 32 | 0.2672 *pooled_weighted_scaled* (12/15) | 0.2714 (12/15) | **-0.0042** | yes |
| BCIC2020-3 (5 phrases) | plateau_8_30 | prefix | 32 | 0.2761 *pooled_weighted_scaled* (11/15) | 0.2628 (11/15) | **+0.0133** | yes |
| ds003626 inner (4 words) | filterbank_full | random | 16 | 0.2535 *pooled_scaled* (0/10) | 0.2483 (0/10) | **+0.0052** | no — both at chance |
| ds003626 inner (4 words) | filterbank_full | prefix | 16 | 0.2668 *pooled* (0/10) | 0.2339 (0/10) | **+0.0329** | no — both at chance |
| ds003626 inner (4 words) | plateau_8_30 | random | 16 | 0.2418 *pooled_weighted_scaled* (0/10) | 0.2439 (0/10) | **-0.0020** | no — both at chance |
| ds003626 inner (4 words) | plateau_8_30 | prefix | 16 | 0.2533 *pooled_weighted* (0/10) | 0.2657 (0/10) | **-0.0124** | no — both at chance |
| KaraOne imagined (4 words) | filterbank_full | random | 6 | 0.2942 *pooled_weighted_scaled* (0/14) | 0.2856 (0/14) | **+0.0086** | no — both at chance |
| KaraOne imagined (4 words) | plateau_8_30 | random | 6 | 0.2821 *pooled_weighted* (0/14) | 0.2669 (0/14) | **+0.0153** | no — both at chance |
| KaraOne imagined (4 words) | plateau_8_30 | prefix | 6 | 0.3056 *pooled_weighted_scaled* (3/14) | 0.2917 (1/14) | **+0.0139** | no — both at chance |

**Across the 4 informative comparison(s), pooling wins 1 and target-only wins 3.**
(7 further comparisons are excluded because both arms sit at chance;
they split 5/2, which is what arbitrary ordering looks like.)

**So the corrections change the diagnosis without changing the
conclusion.** Pooling was not catastrophic, it was diluted, and
correcting the dilution recovers most of the loss — but corrected
pooling still does not beat simply using the user's own labelled
trials, on the one corpus where the comparison means anything.

The engineering advice is unchanged and is now better supported,
because the standard fixes were tried rather than skipped: **at
these trial counts, collect data from the user; do not pool other
subjects.** S3's alignment ablation reached the same conclusion
from the opposite direction, and the two together are stronger
than either alone.

What the corrections DO buy is a fair statement of the cost:
pooling done properly is roughly NEUTRAL, not harmful. The
original "pooling loses 26 of 32" was an artifact of comparing
against an un-weighted fit.

## Limits

- **This is NOT subject-independent performance and must never be
  reported as such.** It uses target LABELS, which PROTOCOL.md invariant 3
  permits only in an explicitly named calibration experiment. Every run
  is logged under protocol `SC-LOSO`.
- **Band-power only.** True trunk-freezing fine-tuning is a
  neural-network operation and needs the EEGNet arm; for a linear model
  the whole classifier is the head, so `target_only` is its analogue.
- **The n range is set by the corpora, not by us.** KaraOne caps at 6
  trials per class. A corpus with hundreds of trials per class per
  subject could show a curve that only begins where ours ends.
- **No shuffle control on these cells.** The parent LOSO cells carry
  one; these are a different protocol and inherit nothing (invariant 5).

## Provenance

`scripts/calibration_curve.py` → `result_logs/s8_calibration_cells.json`
(182 cells, 1129 s, 10 draws per
n). Seed 42, `OMP_NUM_THREADS=4`. Rendered by
`scripts/make_calibration_report.py`. The n=0 point is asserted equal to
a freshly computed plain-LOSO pass at runtime, not compared against a
stored value.
