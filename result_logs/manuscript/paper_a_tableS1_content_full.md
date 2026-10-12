**Table S1. The run behind every cell of Tables 3 and 4.** Each identifier names an append-only record released with the analysis code, carrying that run's configuration, its per-fold split hashes and its per-subject results.

| task | protocol | decoder | accuracy | run identifier |
|---|---|---|---|---|
| BCIC2020-3 · 5 imagined phrases | within-subject (pooled 5-fold) | bandpower_lr | 0.3273 | 20260820_140120_bandpower_lr_bcic2020_within-subject-5fold |
| BCIC2020-3 · 5 imagined phrases | within-subject (honest) | bandpower_lr | 0.3147 | 20260821_135506_bandpower_lr_bcic2020_leave-one-block-out |
| BCIC2020-3 · 5 imagined phrases | LOSO | bandpower_lr | 0.2063 | 20260820_140122_bandpower_lr_bcic2020_LOSO |
| ds003626 · 4 words · INNER | within-subject (pooled 5-fold) | bandpower_lr | 0.2595 | 20260802_002846_bandpower_lr_inner_speech_within-subject-5fold |
| ds003626 · 4 words · INNER | within-subject (honest) | bandpower_lr | 0.2786 | 20260821_151002_bandpower_lr_inner_speech_LOSSO-(leave-one-session-out) |
| ds003626 · 4 words · INNER | LOSO | bandpower_lr | 0.2590 | 20260802_002905_bandpower_lr_inner_speech_LOSO |
| ds003626 · 4 words · PRONOUNCED | within-subject (pooled 5-fold) | eegnet | 0.3422 † | 20260731_100855_eegnet_inner_speech_within-subject-5fold |
| ds003626 · 4 words · PRONOUNCED | LOSO | eegnet | 0.2511 † | 20260818_162813_eegnet_inner_speech_LOSO |
| KaraOne · 4 words · IMAGINED | within-subject (pooled 5-fold) | bandpower_lr | 0.2985 | 20260821_130640_bandpower_lr_karaone_within-subject-5fold |
| KaraOne · 4 words · IMAGINED | within-subject (honest) | bandpower_lr | 0.2583 | 20260821_130641_bandpower_lr_karaone_leave-one-block-out |
| KaraOne · 4 words · IMAGINED | LOSO | bandpower_lr | 0.2643 | 20260821_130641_bandpower_lr_karaone_LOSO |
| KaraOne · 7 phonemes · IMAGINED | within-subject (pooled 5-fold) | phase_lr | 0.1603 † | 20260903_170441_phase_lr_karaone_within-subject-5fold |
| KaraOne · 7 phonemes · IMAGINED | LOSO | phase_lr | 0.1570 † | 20260903_170517_phase_lr_karaone_LOSO |
| KaraOne · 7 phonemes · SPOKEN | within-subject (pooled 5-fold) | eegnet | 0.1712 † | 20260819_081011_eegnet_karaone_within-subject-5fold |
| KaraOne · 7 phonemes · SPOKEN | LOSO | eegnet | 0.1543 † | 20260819_084343_eegnet_karaone_LOSO |

*Accuracy is repeated from Table 3 so that a row can be matched to it at a glance. Every other metric for these cells, and the definitions behind them, are given in Tables 3 and 4 of the main text; this table adds only the provenance. Each identifier encodes the run's timestamp, decoder, corpus and protocol.*
