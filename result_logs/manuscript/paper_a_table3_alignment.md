**Table 6. Does subject-level alignment rescue cross-subject decoding? LOSO, band-power decoder, 8–30 Hz.**

| corpus | alignment | accuracy | lift | sig. threshold | subj ≥ thr | Wilcoxon p | uses target unlabelled | run_id |
|---|---|---|---|---|---|---|---|---|
| bcic2020 | none | 0.2080 | — | 0.235 | 3/15 | 0.0956 | False | 20260820_161905_bandpower_lr_bcic2020_LOSO |
| bcic2020 | ea_inductive10 | 0.2063 | -0.0017 | 0.235 | 2/15 | 0.2131 | True | 20260820_162013_bandpower_lr_bcic2020_LOSO |
| bcic2020 | ea_inductive20 | 0.2122 | +0.0042 | 0.235 | 3/15 | 0.0625 | True | 20260820_162038_bandpower_lr_bcic2020_LOSO |
| bcic2020 | ea_inductive40 | 0.2055 | -0.0025 | 0.235 | 2/15 | 0.2534 | True | 20260820_162103_bandpower_lr_bcic2020_LOSO |
| bcic2020 | ea_transductive | 0.2013 | -0.0067 | 0.235 | 1/15 | 0.4129 | True | 20260820_161933_bandpower_lr_bcic2020_LOSO |
| bcic2020 | ra | 0.2052 | -0.0028 | 0.235 | 2/15 | 0.3661 | True | 20260820_162202_bandpower_lr_bcic2020_LOSO |
| inner_speech | none | 0.2453 | — | 0.305 | 0/10 | 0.7051 | False | 20260820_162220_bandpower_lr_inner_speech_LOSO |
| inner_speech | ea_inductive10 | 0.2402 | -0.0052 | 0.305 | 0/10 | 0.8516 | True | 20260820_162250_bandpower_lr_inner_speech_LOSO |
| inner_speech | ea_inductive20 | 0.2440 | -0.0014 | 0.305 | 0/10 | 0.7422 | True | 20260820_162305_bandpower_lr_inner_speech_LOSO |
| inner_speech | ea_inductive40 | 0.2490 | +0.0037 | 0.305 | 0/10 | 0.4531 | True | 20260820_162319_bandpower_lr_inner_speech_LOSO |
| inner_speech | ea_transductive | 0.2539 | +0.0086 | 0.305 | 0/10 | 0.2373 | True | 20260820_162237_bandpower_lr_inner_speech_LOSO |
| inner_speech | ra | 0.2462 | +0.0008 | 0.305 | 0/10 | 0.8242 | True | 20260820_162641_bandpower_lr_inner_speech_LOSO |
| karaone | none | 0.2390 | — | 0.367 | 0/14 | 0.7357 | False | 20260820_162647_bandpower_lr_karaone_LOSO |
| karaone | ea_inductive10 | 0.2771 | +0.0381 | 0.367 | 1/14 | 0.0691 | True | 20260820_162656_bandpower_lr_karaone_LOSO |
| karaone | ea_inductive20 | 0.2631 | +0.0241 | 0.367 | 1/14 | 0.2662 | True | 20260820_162700_bandpower_lr_karaone_LOSO |
| karaone | ea_inductive40 | 0.2753 | +0.0363 | 0.367 | 1/14 | 0.0494 | True | 20260820_162704_bandpower_lr_karaone_LOSO |
| karaone | ea_transductive | 0.2780 | +0.0390 | 0.367 | 2/14 | 0.0447 | True | 20260820_162652_bandpower_lr_karaone_LOSO |
| karaone | ra | 0.2771 | +0.0381 | 0.367 | 2/14 | 0.1044 | True | 20260820_162711_bandpower_lr_karaone_LOSO |

*Euclidean alignment (He & Wu 2020) and Riemannian re-centring (Zanini et al. 2018), fitted per subject from that subject's own trials with no shared reference and no labels. `inductiveK` uses only that subject's first K trials, which is the deployable variant. **0 of 18 cells clear threshold; 0 survive Benjamini-Hochberg across the family (best adjusted p = 0.311).***

