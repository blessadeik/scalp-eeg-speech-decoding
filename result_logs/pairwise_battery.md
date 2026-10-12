# Does pairwise word separability replicate across corpora?

**VERDICT: NO. It is a BCIC2020-3 result.**

`result_logs/per_word_accuracy.md` found that all 10 BCIC2020-3 phrase
pairs separate above chance within subject, including in the 8–13 Hz mu
band — the one band below the ~20 Hz floor of surface EMG
(Muthukumaraswamy 2013, Front Hum Neurosci 7:138) and therefore the one
the myogenic account cannot reach. That was called "the closest thing to a
positive control this project has produced". A single-corpus effect is a
hint, so this runs the identical test on all three corpora at a matched
128 Hz / 1–45 Hz.

Within subject, in mu: BCIC2020-3 **0.5577** (10/10 pairs surviving FDR); ds003626 **0.5087** (0/6); KaraOne **0.5132** (0/6).

**Both nulls are informative, which was not a foregone conclusion** —
see §3. At the subject level, both corpora's 95% CIs exclude an
effect the size of BCIC2020-3's, so neither is merely underpowered.
The margins are narrow (0.031, 0.017), so what is excluded is a
BCIC-sized effect specifically, not any effect at all.

---

## 1. The grid

Band-power decoder, C=0.1, seed 42, `OMP_NUM_THREADS=4`. Chance 0.500
everywhere. Each cell is the mean over that corpus's word pairs (50-draw null on every cell).

### Within-subject (5-fold)

| corpus | pairs | trials/subj | thr | 8–13 Hz (mu) | 8–30 Hz (mu/beta) | 30–45 Hz (top of this cache) |
|---|---|---|---|---|---|---|
| BCIC2020-3 — 5 imagined phrases (15 subj) | 10 | 160 | 0.569 | 0.5577 (10/10) | 0.5853 (10/10) | 0.6539 (10/10) |
| ds003626 — 4 inner-speech words (10 subj) | 6 | 111 | 0.586 | 0.5087 (0/6) | 0.4877 (0/6) | 0.4772 (0/6) |
| KaraOne — 4 imagined words (14 subj) | 6 | 24 | 0.708 | 0.5132 (0/6) | 0.5332 (0/6) | 0.5544 (0/6) |

### Cross-subject (loso)

| corpus | pairs | trials/subj | thr | 8–13 Hz (mu) | 8–30 Hz (mu/beta) | 30–45 Hz (top of this cache) |
|---|---|---|---|---|---|---|
| BCIC2020-3 — 5 imagined phrases (15 subj) | 10 | 160 | 0.569 | 0.5108 (0/10) | 0.5107 (1/10) | 0.5115 (0/10) |
| ds003626 — 4 inner-speech words (10 subj) | 6 | 111 | 0.586 | 0.4935 (0/6) | 0.4984 (0/6) | 0.4950 (0/6) |
| KaraOne — 4 imagined words (14 subj) | 6 | 24 | 0.708 | 0.5038 (0/6) | 0.5138 (0/6) | 0.5052 (0/6) |

Cell format: mean accuracy (pairs surviving BH-FDR within that corpus).
FDR is applied **within** each corpus, not across all three: they are
separate questions asked of separate instruments with different trial
counts and thresholds, and pooling would make KaraOne's column depend on
whether BCIC2020-3 happened to run in the same invocation.

## 2. The frequency ladder — and the corpus that does not have one

S18, S17 and S2 C8 all turned on the same signature: accuracy climbing
with frequency, which is the myogenic shape rather than the mu/beta ERD
shape. Within subject, across these three corpora:

| corpus | 8–13 Hz | 8–30 Hz | 30–45 Hz | direction |
|---|---|---|---|---|
| BCIC2020-3 — 5 imagined phrases (15 subj) | 0.5577 | 0.5853 | 0.6539 | **rises** |
| ds003626 — 4 inner-speech words (10 subj) | 0.5087 | 0.4877 | 0.4772 | **falls** |
| KaraOne — 4 imagined words (14 subj) | 0.5132 | 0.5332 | 0.5544 | **rises** |

**ds003626 inner speech is the only corpus in this project whose
ladder runs the other way** — accuracy is highest in mu and falls
monotonically to 0.4772 at 30–45 Hz, below chance. That is
consistent with S2 C8, which found the muscular contamination in
ds003626's **pronounced** condition; the inner condition was never
implicated, and it does not show the signature here either.

Read carefully, though: this is a ladder over cells that are all at
chance. "No myogenic signature" and "no signal" are both true of
ds003626 inner speech, and the absence of contamination is not
evidence of content.

## 3. Is the failure to replicate real, or just less power?

This is the question that decides what the report means, so it gets
numbers rather than a caveat sentence.

The interval below is a BCa bootstrap 95% CI with **subjects** as the
unit: each subject's accuracy is first averaged over that corpus's pairs,
because the pairs share subjects and are not independent.

| corpus | trials/pair/subj | subjects | per-subj thr | mu lift | 95% CI (subject-level) |
|---|---|---|---|---|---|
| BCIC2020-3 — 5 imagined phrases (15 subj) | 160 | 15 | 0.569 | +0.0577 | [0.5377, 0.5693] |
| ds003626 — 4 inner-speech words (10 subj) | 111 | 10 | 0.586 | +0.0087 | [0.4833, 0.5268] |
| KaraOne — 4 imagined words (14 subj) | 24 | 14 | 0.708 | +0.0132 | [0.4782, 0.5405] |

**ds003626.** Its interval reaches 0.5268 — a lift of +0.0268. BCIC2020-3's observed
lift is +0.0577, which lies OUTSIDE that interval, so this corpus
**can** rule out a BCIC-sized effect: the failure to replicate is
a real negative, not an absence of power.

State the margin honestly, though — it is 0.0310, which is
narrow. This excludes a BCIC-sized effect and no more: an effect
of +0.0268 would sit at the top of the
interval and would not have been distinguished from chance. The
claim is "ds003626 does not show an effect as large as
BCIC2020-3's", not "ds003626 has no effect".

**KaraOne.** Its interval reaches 0.5405 — a lift of +0.0405. BCIC2020-3's observed
lift is +0.0577, which lies OUTSIDE that interval, so this corpus
**can** rule out a BCIC-sized effect: the failure to replicate is
a real negative, not an absence of power.

State the margin honestly, though — it is 0.0173, which is
narrow. This excludes a BCIC-sized effect and no more: an effect
of +0.0405 would sit at the top of the
interval and would not have been distinguished from chance. The
claim is "KaraOne does not show an effect as large as
BCIC2020-3's", not "KaraOne has no effect".

The driver is trials per subject, and it is not close: 160 for BCIC2020-3, 111 for ds003626, 24 for KaraOne. KaraOne's ~12 trials
per class per subject has been named as the binding constraint in this
project since S0; here it shows up as a per-subject threshold of 0.708,
which no cell in any corpus reaches on average.

## 4. The shuffle controls, and three flags that were withdrawn

Every one of the 132 cells carries a 50-draw empirical null.

At 50 draws, **3 cells were
flagged `null_mean_above_chance`** — the check for a pipeline that
manufactures signal from permuted labels, and the flag sets
`status: INVALID`. 3 of 132 is 2.3%, which is
about the false-positive rate a one-sided 2-SE test produces by
construction. Rather than say so and move on, each was re-run at 200
draws:

| corpus | band | pair | z at 50 | z at 200 | flag |
|---|---|---|---|---|---|
| inner_speech | 8–13 Hz (mu) | inner/up vs inner/down | +2.99 | +1.37 | **withdrawn** |
| inner_speech | 8–30 Hz (mu/beta) | inner/up vs inner/left | +2.16 | +0.75 | **withdrawn** |
| bcic2020 | 30–45 Hz (top of this cache) | Hello vs Thank you | +2.15 | +1.70 | **withdrawn** |

**All 3 withdraw.** No null mean is above chance anywhere
in this family once the null is estimated properly. The three
cells remain `INVALID`, but now for the only reason that applies
to most cells here — they are at chance — not because the
pipeline invents signal.

The practical lesson is worth keeping: **50 draws is enough to
locate a null mean, not to adjudicate a 2-SE flag on one.** A
family this size will throw ~3 such flags every time it is run at
50. Either run 200, or re-test the flags — but do not report a
50-draw flag as a finding.

One protocol asymmetry, consistent with S17 and with
`src/eval/shuffle_control.py`: within-subject nulls sit below chance
while LOSO nulls sit on it. KaraOne shows this most strongly — its
within-subject nulls average 0.4563 against 0.4982 under LOSO — because
with ~24 trials per subject, training on permuted labels from that
same subject is maximally misleading. Use the binomial threshold and
the group test to ask "is this above chance", not the empirical p.

## 5. What this does to the Phase 3 claim

**It narrows it, and the narrowed version should be what gets written
up.** "The pipeline finds pairwise imagined-speech structure in mu" is
not supported. **"BCIC2020-3 contains pairwise imagined-speech structure
in mu, within subject, which neither ds003626 nor KaraOne reproduces at
a magnitude their own data could have detected"** is.

Two readings survive the data, and this battery does not separate them:

1. **The effect is corpus-specific and real.** BCIC2020-3's classes are
   whole phrases (*Hello*, *Help me*, *Stop*, *Thank you*, *Yes*), not
   four direction words or four monosyllables, and its trials are
   longer. An effect could genuinely exist there and not in a 4-way
   minimal contrast — in which case what BCIC2020-3 decodes is closer to
   utterance-level structure than to word identity.
2. **The effect is a BCIC2020-3 artifact** of a kind the band split does
   not catch — S18 already measured 4-repetition run-order clusters in
   this corpus, and Phase 1's weight maps failed their consistency gate,
   so there is no spatial evidence either way.

The third reading a reader would reach for — *the other corpora are
simply too small* — is the one §3 rules out, for both of them. That is
what makes this a result rather than a shrug, and it is why the CI
column was computed at subject level rather than eyeballed.

**Which of readings 1 and 2 is right is now the most valuable open
question in the project**, because reading 1 would be this project's
first genuine positive and reading 2 would close the last route to one.
The discriminating experiment is not more corpora: it is S2B's gate
battery on the BCIC2020-3 mu cells, which does not exist yet.

**Nothing here touches the cross-subject null, which holds in every
corpus, every band and every cell.** Zero of the 66 cross-subject cells
outside BCIC2020-3 survive FDR, and the one BCIC2020-3 cell that does
sits at +0.03 above chance.

## Limits

- **50-draw nulls, not 200.** 200 across 132 cells is ~9 h; 50 took 22 min and locates each null mean to a
  standard error of 0.0027, which is ample for the question "where
  is this null". It is NOT ample for adjudicating a 2-SE flag on an
  individual cell, which is why the three flags were re-run at 200 (§4).
- **30–45 Hz is not 62–100 Hz.** No 128 Hz cache can reach above 45 Hz,
  so the top band here is a proxy for "top of the spectrum", not the
  band that indicted BCIC2020-3 in S18. The BCIC2020-3 column is directly
  comparable to the other two; it is not comparable to the 256 Hz cells
  in `per_word_accuracy.md`.
- **One window per corpus, never optimised** — 0–3.1 s for BCIC2020-3,
  1.0–3.5 s for ds003626, 0–5.0 s for KaraOne. S10 has not run. A
  mis-set window would depress a corpus uniformly across bands and could
  look exactly like a failure to replicate.
- **Band-power only.** EEGNet is not run here; S16 gives it a LOSO
  detection floor of 2.16 µV against band-power's 0.54 µV, so it is the
  less sensitive instrument, but the comparison belongs in the record.

## Provenance

`scripts/pairwise_battery.py` → `result_logs/pairwise_battery_cells.json`
(132 cells, 1319 s). Rendered by
`scripts/make_pairwise_battery_report.py`. Caches:
- `bcic2020_imagined5_128.0hz_1.0-45.0`
- `inner_speech_c1_action_128.0hz_1.0-45.0`
- `karaone_imagined_words_t0.0-5.0_128.0hz_1.0-45.0` — channels: scalp, re-referenced (J2)
