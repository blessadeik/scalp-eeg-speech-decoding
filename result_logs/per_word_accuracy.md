# Phase 3 — how accurately does the decoder predict each WORD?

**The question.** Every accuracy this project reports is an N-way forced
choice averaged over classes and subjects. Read alone, BCIC2020-3's 0.33
looks like a decoder that barely works, and it is fair to ask what the
research is for if we cannot say how well a specific word is predicted.
This report answers that from two directions: per-word metrics that were
already logged and never surfaced, and pairwise separability, measured here
for the first time.

## The short answer

**Individual words are not decodable. Individual PAIRS of words are —
within a person, and not across people.**

On BCIC2020-3, every one of the 10 phrase pairs separates above
chance in every band set, and all 40
of the 40 within-subject cells survive Benjamini-Hochberg across the
80-cell family.
The strongest single cell is **Stop vs Thank you at 0.7079** (14/15 subjects
above the 0.569 per-subject threshold; best subject 0.787).

**How much of that is brain rather than muscle — the whole question of
this project — is settled by the band split, and the answer is: some of
it, and less than the headline.**

- **8–13 Hz (mu — entirely below the EMG floor): 0.5574.** Surface EMG is
  broadband from roughly 20 Hz upward (Muthukumaraswamy 2013), so mu is
  the one band here that the myogenic account cannot reach. Every pair
  clears chance there, median 7/15
  subjects above threshold, 10/10 surviving FDR.
- **8–30 Hz (mu/beta plateau): 0.5852.** Adds beta, whose
  upper third overlaps the EMG floor.
- **62–100 Hz (the band S18 flagged as myogenic): 0.6765** — +0.0914 over the plateau, and it takes the median
  subject count from 10/15 to 14/15. This is the band S18 indicted.

So the honest headline is two clauses and both matter: **a two-choice
imagined-speech interface works within subject** — at ~0.56 on signal that
cannot be muscle, ~0.68 once high-frequency power is allowed
in — **and word identity among five is not decodable, by anyone here, in
any band.**

### The clause that matters most here: it does not transfer between people

Every pairwise cell above is **within subject** — the model is trained
and tested on the same person. This project's actual question is
matching an EEG signal to an imagined word *across* participants, and
until 2026-08-20 the pairwise test had never been run that way.

Run under LOSO, the whole effect disappears. Across all 40 cross-subject
cells the mean accuracy is 0.5092 against a chance of
0.500, and only 3 of 40 survive FDR.

| band set | within subject | cross-subject | drop |
|---|---|---|---|
| 8–13 Hz (mu — entirely below the EMG floor) | 0.5574 | 0.5114 | **-0.0460** |
| 8–30 Hz (mu/beta plateau) | 0.5852 | 0.5112 | **-0.0740** |
| 62–100 Hz (the band S18 flagged as myogenic) | 0.6765 | 0.5042 | **-0.1724** |
| 8–30 + 62–100 Hz | 0.6697 | 0.5102 | **-0.1595** |

Two things worth reading off that table.

**The mu effect does not generalise.** 0.5114 cross-subject against
0.5574 within — the one result the myogenic account
could not absorb is a *within-person* result. Whatever mu is carrying
is idiosyncratic to the individual.

**So is the muscle.** The 62–100 Hz band falls from 0.6765 to 0.5042,
the largest drop in the table. That is not a surprise once stated —
everyone's articulatory anatomy, cap placement and jaw geometry differ,
so a myogenic pattern is as subject-specific as a neural one. It does
mean the high-frequency signal cannot be dismissed as "merely" an
artifact that would have transferred trivially; nothing here transfers.

---

## 1. Per-word metrics — from runs that already existed

No new computation. Every logged run has carried `folds[*].per_class` and
`folds[*].confusion` since S0; until now only `make_c8_report.py` read them.
Metrics are pooled over the confusion matrix rather than averaged over
folds, so they reconcile with the matrices and are not distorted by folds of
unequal size.

Each family shows its BEST-accuracy run. When that winner is a
high-frequency cell, the best mu/beta cell is shown beneath it — otherwise
"our best per-word accuracy" would quietly become a muscle number.

| corpus | protocol | cell | acc | chance | thr | Wilcoxon p | decoder |
|---|---|---|---|---|---|---|---|
| BCIC2020-3 — 5 imagined phrases (covert) | within-subject-5fold | best (wide_62_100) | 0.3815 | 0.200 | 0.235 | 0.0003 | bandpower_lr |
| BCIC2020-3 — 5 imagined phrases (covert) | within-subject-5fold | **best 8–30 Hz** (band_20_30) | 0.3082 | 0.200 | 0.235 | 0.0005 | bandpower_lr |
| BCIC2020-3 — 5 imagined phrases (covert) | LOSO | best (—) | 0.2122 | 0.200 | 0.235 | 0.0625 | bandpower_lr |
| ds003626 — 4 INNER-speech direction words | within-subject-5fold | best (plateau_8_30) | 0.2655 | 0.250 | 0.305 | 0.1104 | bandpower_lr |
| ds003626 — 4 INNER-speech direction words | LOSO | best (filterbank_full) | 0.2590 | 0.250 | 0.305 | 0.0947 | bandpower_lr |
| ds003626 — 4 PRONOUNCED direction words (S2 C8: muscular) | LOSO | best (—) | 0.2511 | 0.250 | 0.330 | 0.6436 | eegnet |
| KaraOne — 4 imagined words | within-subject-5fold | best (—) | 0.2667 | 0.250 | 0.367 | 0.2998 | eegnet |
| KaraOne — 4 imagined words | LOSO | best (—) | 0.2780 | 0.250 | 0.367 | 0.0447 | bandpower_lr |
| KaraOne — 11 imagined prompts | within-subject-5fold | best (—) | 0.1197 | 0.091 | 0.140 | 0.0011 | eegnet |
| KaraOne — 11 imagined prompts | LOSO | best (—) | 0.0967 | 0.091 | 0.140 | 0.2220 | eegnet |
| KaraOne — 11 spoken prompts (overt) | within-subject-5fold | best (—) | 0.1630 | 0.091 | 0.139 | 0.0002 | eegnet |
| KaraOne — 11 spoken prompts (overt) | LOSO | best (—) | 0.1149 | 0.091 | 0.139 | 0.0010 | eegnet |
| KaraOne — 7 imagined phonemes | within-subject-5fold | best (—) | 0.1414 | 0.143 | 0.221 | 0.5140 | eegnet |
| KaraOne — 7 spoken phonemes (overt) | within-subject-5fold | best (—) | 0.1712 | 0.143 | 0.218 | 0.0399 | eegnet |
| KaraOne — 7 spoken phonemes (overt) | LOSO | best (—) | 0.1543 | 0.143 | 0.218 | 0.0957 | eegnet |

### Per-word recall, the headline cells

**BCIC2020-3 — 5 imagined phrases (covert)** — bandpower_lr, acc 0.3815, chance 0.200 (`20260820_141927_bandpower_lr_bcic2020_within-subject-5fold`)

| word | recall | precision | F1 | support |
|---|---|---|---|---|
| Hello | 0.374 | 0.367 | 0.370 | 1200 |
| Help me | 0.353 | 0.353 | 0.353 | 1200 |
| Stop | 0.423 | 0.418 | 0.421 | 1200 |
| Thank you | 0.379 | 0.381 | 0.380 | 1200 |
| Yes | 0.378 | 0.390 | 0.383 | 1200 |

**ds003626 — 4 INNER-speech direction words** — bandpower_lr, acc 0.2655, chance 0.250 (`20260802_002803_bandpower_lr_inner_speech_within-subject-5fold`)

| word | recall | precision | F1 | support |
|---|---|---|---|---|
| arriba/up | 0.274 | 0.274 | 0.274 | 559 |
| abajo/down | 0.247 | 0.240 | 0.243 | 559 |
| derecha/right | 0.286 | 0.284 | 0.285 | 559 |
| izquierda/left | 0.250 | 0.261 | 0.255 | 559 |

**KaraOne — 4 imagined words** — eegnet, acc 0.2667, chance 0.250 (`20260819_050129_eegnet_karaone_within-subject-5fold`)

| word | recall | precision | F1 | support |
|---|---|---|---|---|
| gnaw | 0.218 | 0.255 | 0.235 | 174 |
| knew | 0.270 | 0.296 | 0.282 | 174 |
| pat | 0.270 | 0.255 | 0.263 | 174 |
| pot | 0.299 | 0.255 | 0.275 | 174 |

**KaraOne — 11 imagined prompts** — eegnet, acc 0.1197, chance 0.091 (`20260819_081450_eegnet_karaone_within-subject-5fold`)

| word | recall | precision | F1 | support |
|---|---|---|---|---|
| imagined//diy/ | 0.092 | 0.090 | 0.091 | 174 |
| imagined//iy/ | 0.133 | 0.129 | 0.131 | 173 |
| imagined//m/ | 0.161 | 0.141 | 0.150 | 174 |
| imagined//n/ | 0.132 | 0.133 | 0.133 | 174 |
| imagined//piy/ | 0.069 | 0.070 | 0.069 | 174 |
| imagined//tiy/ | 0.115 | 0.110 | 0.112 | 174 |
| imagined//uw/ | 0.121 | 0.119 | 0.120 | 174 |
| imagined/gnaw | 0.144 | 0.152 | 0.147 | 174 |
| imagined/knew | 0.109 | 0.123 | 0.116 | 174 |
| imagined/pat | 0.126 | 0.144 | 0.135 | 174 |
| imagined/pot | 0.126 | 0.120 | 0.123 | 174 |

**KaraOne — 11 spoken prompts (overt)** — eegnet, acc 0.1630, chance 0.091 (`20260819_080222_eegnet_karaone_within-subject-5fold`)

| word | recall | precision | F1 | support |
|---|---|---|---|---|
| spoken//diy/ | 0.117 | 0.130 | 0.123 | 162 |
| spoken//iy/ | 0.155 | 0.145 | 0.150 | 161 |
| spoken//m/ | 0.222 | 0.203 | 0.212 | 162 |
| spoken//n/ | 0.160 | 0.140 | 0.149 | 162 |
| spoken//piy/ | 0.148 | 0.143 | 0.145 | 162 |
| spoken//tiy/ | 0.117 | 0.116 | 0.117 | 162 |
| spoken//uw/ | 0.130 | 0.137 | 0.133 | 162 |
| spoken/gnaw | 0.185 | 0.189 | 0.187 | 162 |
| spoken/knew | 0.167 | 0.181 | 0.174 | 162 |
| spoken/pat | 0.198 | 0.211 | 0.204 | 162 |
| spoken/pot | 0.198 | 0.206 | 0.202 | 162 |

**KaraOne — 7 imagined phonemes** — eegnet, acc 0.1414, chance 0.143 (`20260819_083257_eegnet_karaone_within-subject-5fold`)

| word | recall | precision | F1 | support |
|---|---|---|---|---|
| imagined//diy/ | 0.121 | 0.117 | 0.119 | 174 |
| imagined//iy/ | 0.185 | 0.189 | 0.187 | 173 |
| imagined//m/ | 0.218 | 0.184 | 0.200 | 174 |
| imagined//n/ | 0.144 | 0.169 | 0.155 | 174 |
| imagined//piy/ | 0.069 | 0.075 | 0.072 | 174 |
| imagined//tiy/ | 0.126 | 0.118 | 0.122 | 174 |
| imagined//uw/ | 0.138 | 0.144 | 0.141 | 174 |

**KaraOne — 7 spoken phonemes (overt)** — eegnet, acc 0.1712, chance 0.143 (`20260819_081011_eegnet_karaone_within-subject-5fold`)

| word | recall | precision | F1 | support |
|---|---|---|---|---|
| spoken//diy/ | 0.142 | 0.145 | 0.143 | 162 |
| spoken//iy/ | 0.186 | 0.186 | 0.186 | 161 |
| spoken//m/ | 0.235 | 0.208 | 0.220 | 162 |
| spoken//n/ | 0.160 | 0.183 | 0.171 | 162 |
| spoken//piy/ | 0.167 | 0.168 | 0.167 | 162 |
| spoken//tiy/ | 0.160 | 0.149 | 0.155 | 162 |
| spoken//uw/ | 0.154 | 0.163 | 0.159 | 162 |

**Is any single word carrying the result?** No. Across the 14 headline
cells the median best-minus-worst recall spread is **0.092**; the
widest is **0.224** (KaraOne — 4 imagined words, LOSO: pot best, pat worst).

For comparison, "one easy word plus the rest at chance" would show a
spread of roughly the headroom above chance — several times what is seen
here on every cell but that one. So the aggregate accuracies are
uniformly weak N-way discrimination, not an average concealing one
decodable word. That rules out the most attractive rescue there was:
dropping to the subset of words that work. There is no such subset.

### Confusion geometry — do errors track articulatory length?

BCIC2020-3's phrases differ in length (*Stop*, *Yes* = 1 syllable; the
other three = 2). A decoder reading articulatory duration confuses
phrases of equal length; one reading linguistic identity has no reason
to. Expected is computed by redistributing each row's own off-diagonal
mass uniformly, so it reflects the actual support rather than assuming a
uniform matrix.

| cell | protocol | observed | expected | difference |
|---|---|---|---|---|
| wide_62_100 | within-subject-5fold | 0.4247 | 0.4031 | +0.0216 |
| band_20_30 | within-subject-5fold | 0.4341 | 0.4034 | +0.0307 |
| bandpower_lr | LOSO | 0.3755 | 0.3999 | -0.0244 |

The differences are small — range -0.0244 to +0.0307, positive in 2 of 3 cells
and negative in 1. This is a descriptive statistic on the
pooled matrix with no test attached, and on its own it supports nothing.
It is reported because the 2026 cross-dataset evaluation independently
attributes cross-category gains on this dataset to *imagery duration*, so
a reader will ask whether our matrices show the same thing. **The most
that can be said is: weakly, and not consistently across protocols.** The
pairwise split in §2 is the better-powered version of the same question.

---

## 2. Pairwise separability — new runs, BCIC2020-3

A 5-way accuracy of 0.33 cannot distinguish *uniformly poor* from *good
pairwise, diluted by a 5-way forced choice*. Pairwise balanced accuracy
is also the metric the careful literature has settled on so corpora with
different class counts can be compared: the 2026 cross-dataset evaluation
(researchsquare rs-9694892) reports a best model of **0.627** here.

All 4 band sets read the same 256 Hz / 1–100 Hz cache, so the
comparison between them is internal and fair. It is **not** comparable to
the 128 Hz cells elsewhere in the project — see `docs/DATASETS.md` §2.3b
on brick-wall masking.

15 subjects, n = 160 test trials per subject, per-subject threshold
0.569, chance 0.500. Every cell carries a 200-draw empirical null.

### Within-subject (5-fold)

Accuracy, with (subjects ≥ threshold) beside it:

| pair | 8–13 Hz | 8–30 Hz | 62–100 Hz | both | same length? |
|---|---|---|---|---|---|
| Hello vs Help me | 0.5367 (5/15) | 0.5754 (9/15) | 0.6525 (14/15) | 0.6517 (15/15) | yes |
| Hello vs Stop | 0.5633 (8/15) | 0.5958 (11/15) | 0.6675 (15/15) | 0.6637 (13/15) | no |
| Hello vs Thank you | 0.5483 (6/15) | 0.5742 (8/15) | 0.6554 (14/15) | 0.6388 (13/15) | yes |
| Hello vs Yes | 0.5483 (6/15) | 0.5767 (9/15) | 0.6621 (14/15) | 0.6721 (14/15) | no |
| Help me vs Stop | 0.5787 (9/15) | 0.6071 (12/15) | 0.6746 (13/15) | 0.6792 (14/15) | no |
| Help me vs Thank you | 0.5417 (5/15) | 0.5500 (7/15) | 0.6671 (14/15) | 0.6638 (14/15) | yes |
| Help me vs Yes | 0.5492 (5/15) | 0.5804 (9/15) | 0.6771 (14/15) | 0.6750 (14/15) | no |
| Stop vs Thank you | 0.5721 (10/15) | 0.6067 (11/15) | 0.7079 (14/15) | 0.6804 (14/15) | no |
| Stop vs Yes | 0.5667 (8/15) | 0.5929 (10/15) | 0.6942 (15/15) | 0.6721 (14/15) | yes |
| Thank you vs Yes | 0.5687 (9/15) | 0.5925 (10/15) | 0.7071 (15/15) | 0.7008 (15/15) | no |

| band set | mean | min | max | median subj ≥ thr | survive FDR | null mean | cells clearing their null |
|---|---|---|---|---|---|---|---|
| 8–13 Hz (mu — entirely below the EMG floor) | **0.5574** | 0.5367 | 0.5787 | 7/15 | 10/10 | 0.4899 | 10/10 |
| 8–30 Hz (mu/beta plateau) | **0.5852** | 0.5500 | 0.6071 | 10/15 | 10/10 | 0.4901 | 10/10 |
| 62–100 Hz (the band S18 flagged as myogenic) | **0.6765** | 0.6525 | 0.7079 | 14/15 | 10/10 | 0.4910 | 10/10 |
| 8–30 + 62–100 Hz | **0.6697** | 0.6388 | 0.7008 | 14/15 | 10/10 | 0.4929 | 10/10 |

### Cross-subject (loso)

Accuracy, with (subjects ≥ threshold) beside it:

| pair | 8–13 Hz | 8–30 Hz | 62–100 Hz | both | same length? |
|---|---|---|---|---|---|
| Hello vs Help me | 0.4987 (0/15) | 0.4954 (0/15) | 0.4996 (2/15) | 0.4842 (1/15) | yes |
| Hello vs Stop | 0.5071 (2/15) | 0.5079 (2/15) | 0.5004 (2/15) | 0.5146 (3/15) | no |
| Hello vs Thank you | 0.4996 (0/15) | 0.4996 (0/15) | 0.5021 (2/15) | 0.4958 (1/15) | yes |
| Hello vs Yes | 0.5083 (1/15) | 0.5021 (0/15) | 0.4942 (0/15) | 0.4917 (1/15) | no |
| Help me vs Stop | 0.5279 (3/15) | 0.5158 (3/15) | 0.5221 (3/15) | 0.5379 (6/15) | no |
| Help me vs Thank you | 0.5054 (0/15) | 0.5192 (4/15) | 0.5167 (1/15) | 0.5358 (3/15) | yes |
| Help me vs Yes | 0.5229 (2/15) | 0.5108 (3/15) | 0.4925 (1/15) | 0.5083 (2/15) | no |
| Stop vs Thank you | 0.5121 (3/15) | 0.5208 (4/15) | 0.5083 (2/15) | 0.5296 (4/15) | no |
| Stop vs Yes | 0.5167 (2/15) | 0.5108 (2/15) | 0.5033 (1/15) | 0.5008 (1/15) | yes |
| Thank you vs Yes | 0.5150 (1/15) | 0.5292 (1/15) | 0.5025 (1/15) | 0.5033 (2/15) | no |

| band set | mean | min | max | median subj ≥ thr | survive FDR | null mean | cells clearing their null |
|---|---|---|---|---|---|---|---|
| 8–13 Hz (mu — entirely below the EMG floor) | **0.5114** | 0.4987 | 0.5279 | 2/15 | 0/10 | 0.5000 | 2/10 |
| 8–30 Hz (mu/beta plateau) | **0.5112** | 0.4954 | 0.5292 | 2/15 | 1/10 | 0.4998 | 3/10 |
| 62–100 Hz (the band S18 flagged as myogenic) | **0.5042** | 0.4925 | 0.5221 | 2/15 | 0/10 | 0.4998 | 2/10 |
| 8–30 + 62–100 Hz | **0.5102** | 0.4842 | 0.5379 | 2/15 | 2/10 | 0.5000 | 3/10 |

### The shuffle control, and why 30 cells say `INVALID`

All 80 cells carry a 200-draw empirical null — labels
permuted within subject, run through the identical pipeline.

**No null mean is significantly above chance anywhere.** That is the
test for a pipeline that manufactures signal from permuted labels, and
it passes on every cell in both protocols. Nothing here is broken.

**30 cells are nonetheless logged `status: INVALID`, all of
them LOSO, and all for the same reason: the observed accuracy does not
exceed its own null's 95th percentile.** `src/eval/shuffle_control.py`
says exactly what that means — *"INVALID here means 'not a usable
positive result', not 'the code is broken'"*. Those cells are at
chance, and the flag is the machinery reporting that correctly.

The two protocols also behave differently in a way that validates the
control rather than undermining it:

- **LOSO nulls land on chance** — mean 0.4999 across 40 cells, against 0.500.
- **Within-subject nulls land BELOW chance** — mean 0.4910 across 40 cells,
  flagged `null_mean_below_chance` on 40 of them.
  Permuting a subject's labels and then training on that same subject's
  other folds does not merely remove signal, it trains on actively
  misleading labels, and the model carries the anti-correlation to the
  held-out fold. S17 measured the same thing on KaraOne.

**Consequence for reading the tables above: use the exact binomial
threshold and the group Wilcoxon for "is this above chance", not the
empirical p.** Under a within-subject k-fold the empirical p is
anti-conservative for that question, because the null it compares
against sits below chance. The control answers the separate and equally
necessary question of whether the pipeline invents signal. It does not.

### Reading it

1. **Within subject, every pair beats chance in every band set and all 40 of 40
   cells survive FDR.** That is the answer to "can it tell any two words
   apart": within a person, yes, and reliably. It is the first time this
   project has reported a content effect surviving FDR across its own
   family. **Across people it does not** — see the cross-subject block
   above and point 5 below.

2. **Mu alone reaches 0.5574, and this is the load-bearing
   row.** 8–13 Hz sits entirely below the ~20 Hz floor of surface EMG
   (Muthukumaraswamy 2013, Front Hum Neurosci 7:138), so the myogenic
   explanation that accounts for the ds003626 overt result (S2 C8), the
   KaraOne spoken result (S17) and this dataset's own frequency ladder
   (S18) does not reach it. All 10 pairs clear chance there,
   median 7/15 subjects above threshold,
   10/10 surviving FDR, and every cell passing a
   200-draw within-subject null.

   This is the closest thing to a positive control this project has
   produced. It is not one — a two-way discrimination is not evidence
   that the pipeline can decode speech *content* — but it is the first
   content-adjacent effect here that the muscle account cannot absorb.

   **It does not replicate, and that caveat belongs with every
   quotation of this number.** `result_logs/pairwise_battery.md` ran
   the identical test on ds003626 and KaraOne at a matched 128 Hz /
   1–45 Hz: mu gives 0.5087 (0/6 pairs surviving FDR) and 0.5132
   (0/6) respectively, and at subject level both corpora's 95% CIs
   exclude an effect the size of this one. So the defensible claim is
   about BCIC2020-3, not about the pipeline or about imagined speech
   in general.

3. **The high band adds +0.1192 over mu and
   dominates the pooled figure.** `both` (0.6697) sits closer to
   62–100 Hz alone (0.6765) than to 8–30 Hz (0.5852),
   so the pooled number is mostly the high band. Any comparison against
   the literature's 0.627 must say which figure it is using. Ours are
   0.5574 (mu), 0.5852 (plateau), 0.6765 (high), 0.6697 (pooled).
   **Only the high-band and pooled figures exceed 0.627, and those are the
   two we have separately argued are substantially muscle.** Stated the
   other way: on signal we are willing to defend as neural, we are *below*
   the published best model on this dataset.

4. **Phrase length contributes but does not explain it.** Same-length pairs
   against different-length pairs: 0.5731 vs 0.5932 in
   8–30 Hz (+0.0201), 0.6673 vs 0.6827 in 62–100 Hz (+0.0154)
   and 0.5483 vs 0.5634 in mu (+0.0151).
   With only 4 same-length pairs against 6 this is descriptive, no test is
   attached, and the largest single high-band cell (*Stop vs Thank you*, 0.7079) is a
   different-length pair. The 2026 cross-dataset evaluation attributes its own
   cross-category gains to imagery duration; our data are consistent with
   duration being *a* contributor, not the whole effect.

5. **Nothing transfers across people.** 3 of 40 cross-subject cells
   survive FDR, and the band that mattered most within subject —
   mu — is not among the survivors (0.5114, 0/10 surviving).
   The cells that do survive are:

   - *Help me vs Stop*, 8–30 + 62–100 Hz — 0.5379, 6/15 subjects ≥ 0.569, adj p = 0.0068
   - *Help me vs Thank you*, 8–30 + 62–100 Hz — 0.5358, 3/15 subjects ≥ 0.569, adj p = 0.0165
   - *Thank you vs Yes*, 8–30 Hz — 0.5292, 1/15 subjects ≥ 0.569, adj p = 0.0079

   Read them for what they are: effects of about +0.034 above chance,
   clearing the per-subject threshold in a minority of subjects,
   carried entirely by the group test. A whisper of shared
   structure, not a decoder. Nobody could build an interface on
   this, and it should not be described as cross-subject decoding.

---

## 3. What this changes

**For the thesis.** The project's claim was a cross-subject null. This adds a
*within-subject positive* with a precise scope: pairwise discrimination of
imagined phrases, reliable across all 10 pairs and 15 subjects, with an
explicit split of how much of it survives the myogenic objection. That is a
more useful result than a 5-way number at 0.33, and it is the form a
clinical claim would have to take anyway — a two-choice switch is a real
assistive device; a 5-way selector at 0.33 is not. It is also, honestly, a
**per-user calibrated** device: it needs that person's own labelled trials.

**For the null it is not neutral — it strengthens it, on the axis that
matters most.** The cross-subject claim can now be put at its sharpest:
*even the effect the myogenic account cannot explain, and even reduced to the
easiest possible framing — one pair of words at a time, the same two words in
everyone — does not transfer between people.* Before this, the null rested on
N-way tasks, where a reader could reasonably suspect the framing was simply
too hard. That escape is now closed too, alongside the per-word one: no single
word is decodable while the others fail, and no single pair transfers.

Together with S3 — where six alignment variants moved nothing — the
cross-subject null is now supported from three independent directions:
harder task framing, subject-level distribution alignment, and task
simplification down to binary.

## Limits

- **Pairwise is BCIC2020-3 only.** ds003626 and KaraOne have far fewer trials
  per pair; running the same battery there is the obvious next step and it is
  cheap, but it is not run here and nothing above should be read as applying
  to them.
- **Within-subject 5-fold pools sessions.** BCIC2020-3 is single-session per
  subject so there is no session leak, but there is run-order structure — S18
  measured 4-repetition clusters and showed a run-00→run-02 split still gives
  0.3960, so the effect survives, but the 5-fold figure is the optimistic one.
- **The band split is a spectral argument, not a measurement.** This corpus has
  no EMG channel. Phase 1's weight maps failed their own consistency gate
  (0.078–0.118 against a 0.30 bar), so the spatial evidence is absent rather
  than contrary. The dataset with masseter and laryngeal EMG channels remains
  the only route to settling it by measurement.

## Provenance

`scripts/per_word_report.py` → `result_logs/per_word_cells.json` (15 re-read cells, 80 new logged runs). 
Cache `bcic2020_imagined5_256.0hz_1.0-100.0`, seed 42, `OMP_NUM_THREADS=4`, 
window 0.0–3.105 s. Rendered by
`scripts/make_per_word_report.py`. Family selection is keyed on the CACHE,
not on stored class names, because ds003626 runs predating the S0-PRE-A
relabel carry names from the wrong condition; and it resolves
`result_logs/cache_corrections.json`, which repairs the two `wide_*` runs that
recorded the 128 Hz cache while training on the 256 Hz one.
