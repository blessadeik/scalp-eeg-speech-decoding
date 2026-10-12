# S18 — BCI Competition 2020, Track 3: imagined speech, and what carries it

**VERDICT: MUSCULAR.** A real, strong, well-controlled within-subject effect on
imagined speech — whose spectral profile is myogenic, not neural.

15 subjects · 64 channels · 256 Hz · 6,000 trials · 5 imagined phrases
(*Hello, Help me, Stop, Thank you, Yes*) · 80 trials per class per subject ·
chance 0.200 · per-subject exact-binomial threshold 0.235 (n=400, 5 classes).

Downloaded from [NEMAR nm000113](https://doi.org/10.82901/nemar.nm000113),
CC-BY-4.0; all 45 EDFs SHA256-verified against the dataset manifest.

---

## 1. The headline

| cell | acc | ≥thr | Wilcoxon p |
|---|---|---|---|
| band-power, **within-subject**, 6-band filterbank | **0.3273** | 14/15 | 0.00033 |
| band-power, **within-subject**, 8–30 Hz mu/beta | **0.2980** | 13/15 | 0.00033 |
| band-power, **LOSO**, 8–30 Hz | 0.2080 | 3/15 | 0.096 |
| band-power, **LOSO**, 6-band filterbank | 0.2063 | 2/15 | 0.257 |
| **EEGNet** F1=16/D=4, **LOSO** | 0.1937 | 1/15 | 0.945 |

The EEGNet comparator (2.7 h, `20260820_135839`) lands at 0.1937 against a chance
of 0.200 — i.e. at chance, 95% CI [0.1858, 0.2032]. Both decoders therefore agree
cross-subject, which matters because they fail in different ways: S16 measured
band-power's detection floor at ~0.52 µV under both protocols and EEGNet's at
2.16 µV under LOSO, so this is not one instrument's blind spot. It also matches
the published benchmark for this dataset, where every model tried — foundation
models included — sat at chance across subjects.

Imagined-phrase identity decodes **within subject** in 13–14 of 15 subjects and
**does not transfer across subjects**. That is the same dissociation this
project reports on ds003626 and KaraOne, now on a third corpus, at the highest
trial density available (80 per class per subject against ds003626 inner's ~56
and KaraOne imagined words' ~12).

**It replicates the field.** Recorded in the runner *before* the run:
[arXiv:2607.27268](https://arxiv.org/html/2607.27268) benchmarks this dataset at
25.7–30.2% within-subject and **at chance (~20%) cross-subject for every model
tried**, foundation models included. Our 0.298–0.327 and 0.206–0.208 land inside
both. UGR-MINDVOICE independently reports LOSO word identity at 2.8%.

**The shuffle control passes.** 200 draws of the full pipeline, labels permuted
within subject:

| cell | null mean | null p95 | observed | empirical p | verdict |
|---|---|---|---|---|---|
| plateau_8_30 | 0.1942 | 0.2040 | 0.2980 | 0.005 | OK |
| filterbank_full | 0.1973 | 0.2084 | 0.3273 | 0.005 | OK |

Both nulls sit on chance (0.200), so the pipeline is not manufacturing signal
and the empirical p means what a reader expects — unlike the ds003626
within-subject nulls, which sit *below* chance (see `shuffle_control.py`).

**No tripwire fires.** Within-subject 0.327 is far below the 0.55 absolute
trigger for content; LOSO 0.206 is far below 0.40; and the ordering is the
physiologically expected one, within ≫ LOSO.

**The class-by-time confound is ruled out.** Kruskal–Wallis of trial index
against class, per subject: median p = 0.514, 2 of 15 below 0.05 — within chance
expectation for 15 tests. Class position within a run is random, so the
within-subject result is not drift-by-class.

So: a real effect, correctly ordered, surviving its own null, on a dataset with
no TMS, no overt articulation, and instructions not to move.

---

## 2. Then the band split, and the verdict changes

| band (Hz) | acc | ≥thr | Wilcoxon p |
|---|---|---|---|
| 1–4 | 0.2477 | 11/15 | 0.00116 |
| 4–8 | 0.2428 | 9/15 | 0.00049 |
| 8–13 | 0.2638 | 12/15 | 0.00049 |
| 13–20 | 0.2843 | 14/15 | 0.00032 |
| 20–30 | 0.3082 | 14/15 | 0.00049 |
| **30–45** | **0.3560** | **15/15** | 0.00033 |
| 45–58 | 0.3520 | 14/15 | 0.00033 |
| **62–100** | **0.3815** | **15/15** | 0.00033 |

**Accuracy rises monotonically with frequency and peaks at 62–100 Hz.**

Two things follow immediately.

**30–45 Hz alone (0.3560) beats the entire 6-band filterbank (0.3273)** and
beats the 8–30 Hz mu/beta plateau (0.2980). The lower bands are not adding
signal; they are adding noise to a decoder whose information lives at the top.

**The effect keeps climbing past the 45 Hz ceiling.** Every other cache in this
project stops at 45 Hz. This dataset samples at 256 Hz, so a purpose-built
1–100 Hz cache could look higher — the same move S17 used on KaraOne — and the
highest cell in the whole battery is 62–100 Hz. Bands straddle the un-notched
60 Hz line (45–58, 62–100) and stop at 100 Hz to stay clear of the 120 Hz
harmonic.

A genuine mu/beta speech-motor ERD peaks at 8–30 Hz and *falls* above it. This
does the exact opposite. Surface EMG is broadband and rises through precisely
this range.

**Verdict: MUSCULAR.** The most parsimonious reading of the 8–30 Hz cells
(0.264–0.308) is that they are the low-frequency shoulder of a broadband
myogenic signal, not independent neural content — because a decoder reading
genuine mu/beta would not improve by a further 8 points when moved to 62–100 Hz.

---

## 2b. Three follow-up checks, run because the first draft over-claimed one of them

### The concatenation leak is real as a mechanism and nil as a consequence

The first version of this report asserted that filtering the concatenated
recording "would leak". The mechanism is real and now measured — but so is the
consequence, and it is not what was implied.

| | per-trial filtering | continuous filtering |
|---|---|---|
| \|corr\| between a trial's first 0.5 s and its predecessor's last 0.5 s | 0.1819 | **0.4764** |
| within-subject 5-fold, 8–30 Hz (5 subjects, run-00) | 0.2727 | 0.2693 |

So continuous filtering does mix each trial with its neighbour — the bleed
raises neighbour similarity 2.6× — but it **does not inflate accuracy**
(−0.0033). The reason is that the epoch order is shuffled, so a trial's
neighbour carries no information about its class: the bleed adds noise, not
signal.

Per-trial filtering remains the right default, because it is the only choice
that is correct *independently of how the labels happen to be ordered*. On a
dataset where class order were blocked rather than shuffled, the same bleed
would inflate accuracy substantially. But this report should not have implied
the numbers here were rescued by it, and does not now.

### The epochs contain hidden near-duplicate clusters — which turn out not to matter

The competition protocol presents an auditory cue for 2 s, then a cross mark,
then **four imagined-speech repetitions in a row for that one cue**. The
released epochs are shuffled — the run-length distribution of identical
consecutive labels is near-random (2,493 runs of length 1 against 44 of length
4) — so repetitions of one cue cannot be identified from the file, and the
grouping key was never released.

They are nonetheless still in there. Per subject, a trial's nearest same-class
neighbour sits at a mean cosine distance of **0.173× the median** same-class
distance: tight clusters, exactly as four repetitions of one cue would produce.
Under 5-fold CV those clusters are split across train and test, which is the
grouping violation PROTOCOL.md invariant 4 exists to prevent — and it cannot be
fixed, because the key is absent.

So it was tested instead, using the competition's own separate recordings:
**train on run-00, test on run-02**, where repetitions of a cue cannot straddle
the split.

| band | run-00 → run-02 | pooled 5-fold | ≥thr (n=50, thr 0.320) | Wilcoxon p |
|---|---|---|---|---|
| 62–100 Hz | **0.3960** | 0.3815 | 13/15 | 0.0003 |
| 8–30 Hz | **0.2973** | 0.2982 | 6/15 | 0.0007 |

The effect **survives entirely** — higher, if anything, under the grouping-safe
split. The near-duplicate clusters did not manufacture it, and the band ordering
(62–100 ≫ 8–30) is preserved. The muscular verdict stands and is strengthened.

### What the decoder actually separates

A decoder sees 64 log-power numbers per trial and finds whatever differs; it
does not announce what that is. The confusion structure is what tells you.
Phrases differ in articulatory extent — *Stop* and *Yes* are one syllable,
*Hello*, *Help me* and *Thank you* are two — so a myogenic account predicts
separation along that axis.

| cell | confusion mass inside the same syllable-count group | 1-syll recall | 2-syll recall |
|---|---|---|---|
| 62–100 Hz | **64.4%** (chance for this partition 52.0%) | 0.400 | 0.369 |
| 8–30 Hz | 60.1% | 0.328 | 0.278 |

*Stop* is the best-decoded class in both bands (0.423 and 0.363). The structure
is real but modest — every class is separable to a degree, and syllable count
explains part of the geometry rather than all of it. It is consistent with
articulatory extent contributing, and is not on its own proof of it.

---

## 3. What this means

**Covert articulatory EMG survives an instruction not to move.** Participants
were instructed to imagine speaking *without producing audible speech or overt
mouth movement*, and the strongest decodable signal in their EEG still sits at
62–100 Hz. This is not a criticism of the dataset — it is a property of imagined
speech that the field's benchmarks do not test for, and it is why every
within-subject imagined-speech accuracy in the literature deserves a band split
before it is believed.

**Three datasets, three muscular verdicts.**

| stage | dataset | condition | verdict |
|---|---|---|---|
| S2 C8 | ds003626 | overt speech | MUSCULAR — lip electrodes beat 128 scalp channels |
| S17 | KaraOne | overt speech | MUSCULAR — accuracy rises to 45–100 Hz |
| **S18** | **BCIC2020-3** | **imagined speech** | **MUSCULAR — accuracy rises to 62–100 Hz** |

The first two were overt, where muscle is unsurprising. This one is **imagined**,
which is the paradigm the whole project is about.

**The cross-subject null is unaffected and is now three-times replicated.**
LOSO sits at chance here (0.206, 2–3/15 subjects), on our pipeline, on the
field's benchmark of the same data, and on UGR-MINDVOICE. Whatever carries the
within-subject effect does not generalise across people — which is exactly what
you would expect of each person's idiosyncratic articulatory musculature.

**What the project still lacks** is a demonstration of the pipeline decoding
speech content from a signal *shown to be neural*. This stage did not supply it.
It did supply something the project did not have: a real, strong, fully
controlled positive on imagined speech, localised to the frequency band that
identifies it as muscle. That is a sharper negative result than a null, and it
is a methods contribution in its own right.

---

## 4. Limits

- **No EOG/EMG channels.** This dataset has 64 scalp electrodes and nothing
  else, so the artifact-channel decoder that settled S2 C8 (lip electrodes) and
  was available in S17 (a dedicated EMG channel) cannot be run. The band profile
  *is* the control here, which is weaker evidence than a direct artifact-channel
  measurement, and the verdict is stated with that in mind.
- **The 8–30 Hz cells are not separately disproven.** They clear threshold in
  12–14 of 15 subjects. The claim above is that they are most parsimoniously the
  shoulder of a broadband myogenic signal, not that an independent neural
  component has been excluded.
- **The spatial comparison has now been run — and it does not settle it.** See
  `result_logs/s18_spatial.md`. The decoder weight maps failed their
  pre-registered consistency gate (mean pairwise correlation across subjects
  0.08–0.12 against a 0.30 floor), so no location can be read from them. A ROI
  ablation gives directional support: the temporal chain's advantage over a
  channel-matched central strip **grows with frequency**, +0.0010 at 8–30 Hz to
  +0.0242 at 62–100 Hz (11/15 subjects, Wilcoxon p = 0.025), and at 62–100 Hz
  12 temporal channels beat 20 central ones. But that interaction does not
  survive Bonferroni across the six contrasts run, and the effect is 2.3
  accuracy points. **The verdict below therefore continues to rest principally
  on the frequency profile, not on location**, and the direct test needs an EMG
  channel this corpus does not have.
- **Band-limiting is per trial**, by brick-wall rFFT masking, because this
  dataset's "continuous" recordings are concatenated epochs with zero
  inter-trial signal (see §5). It wraps circularly. Applied identically to every
  band and every trial, so the ladder is internally fair; absolute numbers are
  not comparable to the FIR-filtered caches of the other corpora.
- **LOSO was not band-split.** It is at chance, so there is nothing to localise.

---

## 5. The preprocessing trap this dataset carries

The BIDS conversion concatenated the competition's already-epoched data into one
"continuous" recording per run. Measured, not assumed: **all 5,955 consecutive
trial pairs are exactly back-to-back** (gap 0.0 s, no exceptions), and each EDF
is `n_trials × 3.10546875 s`. There is no inter-trial signal at all.

That inverts this project's usual preprocessing order. Everywhere else the
band-pass is applied to the genuinely continuous recording *before* epoching,
because a 1 Hz high-pass is not realizable on a short window. Here that would
filter each trial together with its **neighbouring trial** — a 1 Hz FIR's
impulse response is ~3.3 s, longer than one 3.105 s trial — and under
`within_subject` k-fold neighbours land in different folds. That is PROTOCOL.md
invariant 4 breached in preprocessing, where no split assertion can see it.

`tests/test_bcic2020_loader.py` asserts both halves: a zeroed trial stays zero
under per-trial filtering, and does **not** under continuous filtering.
`filter_mode="continuous"` exists only to measure that leak and is never the
default.

---

## 6. Provenance

Every number here is read from a logged run JSON in `result_logs/runs/`.
Cells: `result_logs/bcic2020_bandpower_cells.json`,
`bcic2020_bandsplit.json`, `bcic2020_bandsplit_wide.json`,
`bcic2020_bandpower_shuffle.json`.
Caches: `bcic2020_imagined5_128.0hz_1.0-45.0` (the battery) and
`bcic2020_imagined5_256.0hz_1.0-100.0` (the >45 Hz cells).
`OMP_NUM_THREADS=4`, seed 42 throughout.
