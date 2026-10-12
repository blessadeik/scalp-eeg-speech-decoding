**Table 4. Speech content decoding: distribution over classes, an exact test, and the best configuration logged.** The same cells as Table 3, with the accuracy column repeated for reference.

| task | protocol | decoder | accuracy | balanced acc. | macro-F1 | perm. p | target data used? | best logged config |
|---|---|---|---|---|---|---|---|---|
| BCIC2020-3 · 5 imagined phrases | within-subject (pooled 5-fold) | bandpower_lr | 0.3273 | 0.3273 | 0.3270 | 0.0001 | no | 0.3815 (62-100 Hz) |
| BCIC2020-3 · 5 imagined phrases | within-subject (honest) | bandpower_lr | 0.3147 | 0.3147 | 0.3142 | 0.0001 | no | 0.3278 (1-45 Hz bank) |
| BCIC2020-3 · 5 imagined phrases | LOSO | bandpower_lr | 0.2063 | 0.2063 | 0.1796 | 0.2234 | no | 0.2122 (8-30 Hz) |
| ds003626 · 4 words · INNER | within-subject (pooled 5-fold) | bandpower_lr | 0.2595 | 0.2595 | 0.2595 | 0.2439 | no | 0.2655 (8-30 Hz) |
| ds003626 · 4 words · INNER | within-subject (honest) | bandpower_lr | 0.2786 | 0.2788 | 0.2729 | 0.0127 | no | 0.2814 (1-45 Hz bank) |
| ds003626 · 4 words · INNER | LOSO | bandpower_lr | 0.2590 | 0.2590 | 0.2116 | 0.0898 | no | same |
| ds003626 · 4 words · PRONOUNCED | within-subject (pooled 5-fold) | eegnet | 0.3422 † | 0.3422 | 0.3378 | 0.0029 | no | same |
| ds003626 · 4 words · PRONOUNCED | LOSO | eegnet | 0.2511 † | 0.2511 | 0.2466 | 0.4790 | no | same |
| KaraOne · 4 words · IMAGINED | within-subject (pooled 5-fold) | bandpower_lr | 0.2985 | 0.2985 | 0.2992 | 0.0383 | no | same |
| KaraOne · 4 words · IMAGINED | within-subject (honest) | bandpower_lr | 0.2583 | 0.2583 | 0.2490 | 0.3291 | no | 0.2714 (riemann_mdm) |
| KaraOne · 4 words · IMAGINED | LOSO | bandpower_lr | 0.2643 | 0.2643 | 0.2088 | 0.1719 | no | 0.2780 (8-30 Hz) |
| KaraOne · 7 phonemes · IMAGINED | within-subject (pooled 5-fold) | phase_lr | 0.1603 † | 0.1603 | 0.1587 | 0.0926 | no | same |
| KaraOne · 7 phonemes · IMAGINED | LOSO | phase_lr | 0.1570 † | 0.1570 | 0.1524 | 0.0711 | no | same |
| KaraOne · 7 phonemes · SPOKEN | within-subject (pooled 5-fold) | eegnet | 0.1712 † | 0.1712 | 0.1666 | 0.0327 | no | same |
| KaraOne · 7 phonemes · SPOKEN | LOSO | eegnet | 0.1543 † | 0.1545 | 0.1448 | 0.1192 | no | same |

***Balanced accuracy** is macro-averaged recall and **macro-F1** is the unweighted mean of the per-class F1 scores; both are computed from each subject's summed confusion matrix rather than averaged over folds, because neither is linear in the folds. They are reported because accuracy alone cannot distinguish a decoder that is weakly informative about every class from one that has learned a single class, and at 12 trials per class per subject on KaraOne that is a live possibility. Balanced accuracy tracks accuracy on every row, so no cell is carried by a majority class. Macro-F1 does not track it everywhere, and where it falls the gap is informative rather than incidental: it is largest in the cross-subject rows, 0.2063 against 0.1796 on BCIC2020-3 and 0.2590 against 0.2116 on ds003626 inner. A macro-F1 below accuracy at chance means the classifier is not merely uninformative but unevenly so, spreading its predictions unequally across classes. That is what a decoder does when it has found no class structure and is following whatever marginal asymmetry the training subjects happen to carry, and it is consistent with the cross-subject null rather than in tension with it.*

*The **permutation p** is an exact one-sided sign-flip test on the per-subject departures from chance, enumerating all 2^n sign assignments rather than sampling them. It complements the Wilcoxon, which ranks those departures and so discards their magnitude. Neither is a shuffle-label control, which asks the different question of whether the pipeline manufactures signal and is reported in Table 2. **Target data used?** is `no` for every cell here: no configuration in these tables sees the held-out subject's data in any form, labelled or unlabelled. Alignment methods that legitimately use unlabelled target trials are reported separately in Table 6, where the flag is set. The **best logged config** column gives the highest-accuracy cell logged for that combination and names the band it used; where that band lies above 45 Hz the cell is also an exhibit in Table 7's artifact analysis and must not be read as a content result.*
