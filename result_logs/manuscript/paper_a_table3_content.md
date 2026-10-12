**Table 3. Speech content decoding: primary metrics.** The accuracy column is the pre-specified reference configuration, the six-band 1-45 Hz filter bank used by the session-leakage ceiling and by the representation ladder's baseline rung.

| task | protocol | decoder | accuracy | chance | sig. threshold | subj ≥ thr | Wilcoxon p | 95% CI |
|---|---|---|---|---|---|---|---|---|
| BCIC2020-3 · 5 imagined phrases | within-subject (pooled 5-fold) | bandpower_lr | 0.3273 | 0.200 | 0.235 | 14/15 | 0.0003 | [0.305, 0.349] |
| BCIC2020-3 · 5 imagined phrases | within-subject (honest) | bandpower_lr | 0.3147 | 0.200 | 0.235 | 15/15 | < 0.0001 | [0.294, 0.336] |
| BCIC2020-3 · 5 imagined phrases | LOSO | bandpower_lr | 0.2063 | 0.200 | 0.235 | 2/15 | 0.2567 | [0.191, 0.222] |
| ds003626 · 4 words · INNER | within-subject (pooled 5-fold) | bandpower_lr | 0.2595 | 0.250 | 0.305 | 2/10 | 0.2695 | [0.237, 0.288] |
| ds003626 · 4 words · INNER | within-subject (honest) | bandpower_lr | 0.2786 | 0.250 | 0.305 | 2/10 | 0.0137 | [0.261, 0.300] |
| ds003626 · 4 words · INNER | LOSO | bandpower_lr | 0.2590 | 0.250 | 0.305 | 0/10 | 0.0947 | [0.247, 0.270] |
| ds003626 · 4 words · PRONOUNCED | within-subject (pooled 5-fold) | eegnet | 0.3422 † | 0.250 | 0.330 | 5/10 | 0.0020 | [0.307, 0.382] |
| ds003626 · 4 words · PRONOUNCED | LOSO | eegnet | 0.2511 † | 0.250 | 0.330 | 1/10 | 0.6436 | [0.223, 0.295] |
| KaraOne · 4 words · IMAGINED | within-subject (pooled 5-fold) | bandpower_lr | 0.2985 | 0.250 | 0.367 | 2/14 | 0.0257 | [0.247, 0.342] |
| KaraOne · 4 words · IMAGINED | within-subject (honest) | bandpower_lr | 0.2583 | 0.250 | 0.367 | 1/14 | 0.3468 | [0.222, 0.291] |
| KaraOne · 4 words · IMAGINED | LOSO | bandpower_lr | 0.2643 | 0.250 | 0.367 | 1/14 | 0.1811 | [0.240, 0.296] |
| KaraOne · 7 phonemes · IMAGINED | within-subject (pooled 5-fold) | phase_lr | 0.1603 † | 0.143 | 0.221 | 3/14 | 0.1446 | [0.140, 0.188] |
| KaraOne · 7 phonemes · IMAGINED | LOSO | phase_lr | 0.1570 † | 0.143 | 0.221 | 0/14 | 0.0490 | [0.138, 0.173] |
| KaraOne · 7 phonemes · SPOKEN | within-subject (pooled 5-fold) | eegnet | 0.1712 † | 0.143 | 0.218 | 3/13 | 0.0399 | [0.144, 0.196] |
| KaraOne · 7 phonemes · SPOKEN | LOSO | eegnet | 0.1543 † | 0.143 | 0.218 | 1/13 | 0.0957 | [0.140, 0.174] |

*The reference configuration is chosen by BAND, never by accuracy, so this column cannot be inflated by adding configurations; a dagger marks a row for which no reference configuration exists, where the accuracy shown is the maximum. **Pooled 5-fold** places trials from the same session, and on ds003626 from the same acquisition block, on both sides of the split and is therefore optimistic; it is reported because the literature uses it. **Honest** is leave-one-session-out for ds003626 and leave-one-block-out elsewhere. The threshold is the exact binomial (Combrisson & Jerbi 2015) at the per-subject test-set size; the group test is a one-sided Wilcoxon signed-rank across subjects; the interval is a BCa bootstrap on the mean. A p below 0.0001 is shown as such rather than rounded to zero. Table 4 reports the same cells under class-balanced metrics and an exact permutation test.*
