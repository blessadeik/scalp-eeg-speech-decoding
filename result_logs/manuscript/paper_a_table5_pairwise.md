**Table 5. Pairwise word separability — the easiest framing the data support. Chance = 0.500 throughout; matched 128 Hz / 1–45 Hz caches.**

| corpus | protocol | band | pairs | mean accuracy | sig. threshold | pairs surviving FDR | 95% CI (subject-level) |
|---|---|---|---|---|---|---|---|
| bcic2020 | within-subject | 8–13 Hz (mu) | 10 | 0.5577 | 0.569 | 10/10 | [0.538, 0.569] |
| bcic2020 | within-subject | 8–30 Hz | 10 | 0.5853 | 0.569 | 10/10 | [0.557, 0.600] |
| bcic2020 | within-subject | 30–45 Hz | 10 | 0.6539 | 0.569 | 10/10 | [0.631, 0.671] |
| bcic2020 | LOSO | 8–13 Hz (mu) | 10 | 0.5108 | 0.569 | 0/10 | [0.503, 0.520] |
| bcic2020 | LOSO | 8–30 Hz | 10 | 0.5107 | 0.569 | 1/10 | [0.500, 0.519] |
| bcic2020 | LOSO | 30–45 Hz | 10 | 0.5115 | 0.569 | 0/10 | [0.504, 0.519] |
| inner_speech | within-subject | 8–13 Hz (mu) | 6 | 0.5087 | 0.586 | 0/6 | [0.483, 0.527] |
| inner_speech | within-subject | 8–30 Hz | 6 | 0.4877 | 0.586 | 0/6 | [0.451, 0.509] |
| inner_speech | within-subject | 30–45 Hz | 6 | 0.4772 | 0.586 | 0/6 | [0.459, 0.498] |
| inner_speech | LOSO | 8–13 Hz (mu) | 6 | 0.4935 | 0.586 | 0/6 | [0.479, 0.503] |
| inner_speech | LOSO | 8–30 Hz | 6 | 0.4984 | 0.586 | 0/6 | [0.492, 0.512] |
| inner_speech | LOSO | 30–45 Hz | 6 | 0.4950 | 0.586 | 0/6 | [0.484, 0.503] |
| karaone | within-subject | 8–13 Hz (mu) | 6 | 0.5132 | 0.708 | 0/6 | [0.478, 0.540] |
| karaone | within-subject | 8–30 Hz | 6 | 0.5332 | 0.708 | 0/6 | [0.510, 0.560] |
| karaone | within-subject | 30–45 Hz | 6 | 0.5544 | 0.708 | 0/6 | [0.499, 0.597] |
| karaone | LOSO | 8–13 Hz (mu) | 6 | 0.5038 | 0.708 | 0/6 | [0.480, 0.525] |
| karaone | LOSO | 8–30 Hz | 6 | 0.5138 | 0.708 | 0/6 | [0.501, 0.525] |
| karaone | LOSO | 30–45 Hz | 6 | 0.5052 | 0.708 | 0/6 | [0.481, 0.523] |

*FDR is Benjamini-Hochberg within each corpus. The CI is a BCa bootstrap with SUBJECTS as the unit — each subject averaged over that corpus's pairs first, because the pairs share subjects. **BCIC2020-3 separates every pair within subject, including in mu, which is below the EMG floor. Neither other corpus reproduces it, and neither is merely underpowered: both CIs exclude an effect the size of BCIC2020-3's. No corpus transfers across subjects.***

