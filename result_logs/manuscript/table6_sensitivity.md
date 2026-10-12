**Table 7. Detection floor — what size of effect would this pipeline have found? A class-dependent 8–30 Hz desynchronization of known amplitude is injected into real ds003626 inner-speech trials.**

| decoder | protocol | injection k | peak amplitude (µV) | accuracy | sig. threshold | subj ≥ thr | Wilcoxon p | detected | seeds |
|---|---|---|---|---|---|---|---|---|---|
| band-power LR | LOSO | 0 | 0 (no-op) | 0.2488 | 0.303 | 0/10 | 0.5898 | no | 1 |
| band-power LR | LOSO | 0.01 | 0.05 | 0.2592 | 0.303 | 1/10 | 0.2734 | no | 1 |
| band-power LR | LOSO | 0.02 | 0.11 | 0.2736 | 0.303 | 2/10 | 0.0371 | no | 1 |
| band-power LR | LOSO | 0.03 | 0.16 | 0.2901 | 0.303 | 3/10 | 0.0039 | no | 1 |
| band-power LR | LOSO | 0.05 | 0.27 | 0.3284 | 0.303 | 7/10 | 0.0013 | no | 3 |
| band-power LR | LOSO | 0.1 | 0.54 | 0.4413 | 0.303 | 9/10 | 0.0010 | yes | 3 |
| band-power LR | LOSO | 0.2 | 1.08 | 0.5925 | 0.303 | 10/10 | 0.0010 | yes | 3 |
| band-power LR | LOSO | 0.4 | 2.16 | 0.7715 | 0.303 | 10/10 | 0.0010 | yes | 1 |
| band-power LR | LOSO | 0.8 | 4.31 | 0.8251 | 0.303 | 10/10 | 0.0010 | yes | 1 |
| band-power LR | within-subject | 0 | 0 (no-op) | 0.2655 | 0.303 | 1/10 | 0.1104 | no | 1 |
| band-power LR | within-subject | 0.01 | 0.05 | 0.2679 | 0.303 | 1/10 | 0.0420 | no | 1 |
| band-power LR | within-subject | 0.02 | 0.11 | 0.2761 | 0.303 | 1/10 | 0.0068 | no | 1 |
| band-power LR | within-subject | 0.03 | 0.16 | 0.2927 | 0.303 | 3/10 | 0.0020 | no | 1 |
| band-power LR | within-subject | 0.05 | 0.27 | 0.3646 | 0.303 | 7/10 | 0.0023 | no | 3 |
| band-power LR | within-subject | 0.1 | 0.54 | 0.5777 | 0.303 | 9/10 | 0.0010 | yes | 3 |
| band-power LR | within-subject | 0.2 | 1.08 | 0.8171 | 0.303 | 10/10 | 0.0010 | yes | 3 |
| band-power LR | within-subject | 0.4 | 2.16 | 0.9304 | 0.303 | 10/10 | 0.0010 | yes | 1 |
| band-power LR | within-subject | 0.8 | 4.31 | 0.9807 | 0.303 | 10/10 | 0.0010 | yes | 1 |
| EEGNet F1=16 D=4 | LOSO | 0 | 0 (no-op) | 0.2439 | 0.303 | 1/10 | 0.7217 | no | 1 |
| EEGNet F1=16 D=4 | LOSO | 0.1 | 0.54 | 0.2526 | 0.303 | 2/10 | 0.5000 | no | 1 |
| EEGNet F1=16 D=4 | LOSO | 0.2 | 1.08 | 0.3037 | 0.303 | 4/10 | 0.0654 | no | 1 |
| EEGNet F1=16 D=4 | LOSO | 0.4 | 2.16 | 0.6618 | 0.303 | 10/10 | 0.0010 | yes | 1 |
| EEGNet F1=16 D=4 | LOSO | 0.8 | 4.31 | 0.7718 | 0.303 | 10/10 | 0.0010 | yes | 1 |
| EEGNet F1=16 D=4 | within-subject | 0 | 0 (no-op) | 0.2434 | 0.303 | 0/10 | 0.7266 | no | 1 |
| EEGNet F1=16 D=4 | within-subject | 0.1 | 0.54 | 0.2476 | 0.303 | 0/10 | 0.6787 | no | 1 |
| EEGNet F1=16 D=4 | within-subject | 0.2 | 1.08 | 0.2567 | 0.303 | 0/10 | 0.1641 | no | 1 |
| EEGNet F1=16 D=4 | within-subject | 0.4 | 2.16 | 0.2579 | 0.303 | 1/10 | 0.2480 | no | 1 |
| EEGNet F1=16 D=4 | within-subject | 0.8 | 4.31 | 0.2881 | 0.303 | 5/10 | 0.0312 | no | 1 |
| EEGNet F1=8 D=2 (banned) | LOSO | 0 | 0 (no-op) | 0.2505 | 0.303 | 0/10 | 0.3594 | no | 1 |
| EEGNet F1=8 D=2 (banned) | LOSO | 0.05 | 0.27 | 0.2462 | 0.303 | 0/10 | 0.7422 | no | 1 |
| EEGNet F1=8 D=2 (banned) | LOSO | 0.1 | 0.54 | 0.2513 | 0.303 | 0/10 | 0.3047 | no | 1 |
| EEGNet F1=8 D=2 (banned) | LOSO | 0.2 | 1.08 | 0.2530 | 0.303 | 0/10 | 0.2344 | no | 1 |
| EEGNet F1=8 D=2 (banned) | LOSO | 0.4 | 2.16 | 0.2459 | 0.303 | 0/10 | 0.6875 | no | 1 |
| EEGNet F1=8 D=2 (banned) | LOSO | 0.8 | 4.31 | 0.2471 | 0.303 | 0/10 | 0.7188 | no | 1 |
| EEGNet F1=8 D=2 (banned) | within-subject | 0 | 0 (no-op) | 0.2392 | 0.303 | 0/10 | 0.8984 | no | 1 |
| EEGNet F1=8 D=2 (banned) | within-subject | 0.05 | 0.27 | 0.2388 | 0.303 | 0/10 | 0.8984 | no | 1 |
| EEGNet F1=8 D=2 (banned) | within-subject | 0.1 | 0.54 | 0.2372 | 0.303 | 0/10 | 0.9053 | no | 1 |
| EEGNet F1=8 D=2 (banned) | within-subject | 0.2 | 1.08 | 0.2331 | 0.303 | 0/10 | 0.9629 | no | 1 |
| EEGNet F1=8 D=2 (banned) | within-subject | 0.4 | 2.16 | 0.2322 | 0.303 | 0/10 | 0.9863 | no | 1 |
| EEGNet F1=8 D=2 (banned) | within-subject | 0.8 | 4.31 | 0.2373 | 0.303 | 0/10 | 0.9980 | no | 1 |

*Detection requires all three of: mean accuracy ≥ mean per-subject threshold, ≥8 of 10 subjects individually above threshold, and group Wilcoxon p < 0.05 — the criterion fixed before the sweep ran. Where several seeds exist, every seed must meet it.*

*This is what turns the null into a bounded claim rather than an absence of evidence: 'we found nothing' becomes 'nothing above X µV was there'. The band-power decoder's floor is k = 0.1, a peak desynchronization of **0.54 µV** — 10% of the ongoing mu/beta amplitude over the central sensorimotor ROI (5.20 µV), sustained 1.5 s — and it holds across three seeds under both protocols. EEGNet at the pinned F1=8/D=2 never detected the effect at any size tested: that configuration cannot fit even a trivially separable target, so every null produced with it measured an untrainable model rather than the data.*

