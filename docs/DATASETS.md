# Datasets — the durable record

Created 2026-07-30 (stage S0-PRE-B) by moving the dataset facts out of `HANDOFF.md`,
which is now superseded. **This is the only copy of information that took full sessions
to establish.** Everything below is verified against the data or the dataset authors'
own source, not recalled.

> **One correction was applied while moving this content.** `HANDOFF.md` recorded the
> ds003626 conditions as `0=inner, 1=pronounced, 2=visualized`. That is **wrong** and was
> wrong project-wide until 2026-07-30. The correct mapping is
> **`0=PRONOUNCED, 1=INNER, 2=visualized`** (S0-PRE-A). The old mapping is preserved here
> only where it is explicitly labelled as the superseded reading. See
> `docs/S0_PRE_A_VERDICT.md` for the seven independent proofs and
> `result_logs/label_corrections.json` for the affected runs.

---

## 1. ds003626 — "Inner Speech" (Nieto et al. 2022, Sci Data 9:52)

10 subjects, 3 sessions each, 128 EEG channels + 8 EXG. Classes are **up / down / right
/ left**, cued by **arrows**. Stimuli are spoken Spanish words.

### 1.1 Condition codes — CORRECTED

| code | condition | trials | runs per session |
|---|---|---|---|
| 0 | **pronounced** (overt speech) | 1128 | 1 |
| 1 | **inner** (covert speech) | 2236 | 2 |
| 2 | visualized | 2276 | 2 |

The 1 : 2 : 2 ratio is the acquisition protocol's own
`Paradigms_order = [1,2,2,3,3]` — one pronounced run, two inner, two visualized, 40
trials each, 200 words per session. About 188 survive epoching.

The trial counts alone identify the mapping: a condition with **half** the trials of the
other two must be the single-run condition, which the protocol says is pronounced.

### 1.2 Derivatives layout — use these, not the raw BDFs

```
derivatives/<sub>/<ses>/<sub>_<ses>_eeg-epo.fif
  200 epochs/session, 256 Hz, tmin=-0.5 tmax=4.0, 128 channels

derivatives/<sub>/<ses>/<sub>_<ses>_events.dat   (pickle, N x 4)
  col0 = onset sample   (unused — epochs are already cut)
  col1 = class      up, down, right, left — SEE THE VERSION WARNING BELOW
  col2 = condition  0=PRONOUNCED, 1=INNER, 2=visualized   <- CORRECTED
  col3 = session

Row i of events.dat == epoch i. No onset alignment needed.
TOTAL AVAILABLE: pronounced=1128, inner=2236, visualized=2276, all 10 subjects
```

Validated clean in 30 of 30 sessions. The derivatives are already filtered and
ICA-cleaned by the dataset authors, so the loader does not re-apply notch/ICA.

> **VERSION WARNING — the class encoding in col1 changed between OpenNeuro
> releases.** Found 2026-08-18 while rebuilding the caches on the second machine.
>
> | release | col1 codes |
> |---|---|
> | **v1.0.0** (`doi:10.18112/openneuro.ds003626.v1.0.0`) — the DOI this project cites, and the source of every run in `result_logs/` | `1=up, 2=down, 3=right, 4=left` |
> | **v2.1.2** (`doi:10.18112/openneuro.ds003626.v2.1.2`) — what `aws s3 sync s3://openneuro.org/ds003626/` serves as of 2026-08-18 | `0=up, 1=down, 2=right, 3=left` |
>
> The version is not inferred: `data/raw/inner_speech/dataset_description.json`
> states `"DatasetDOI": "doi:10.18112/openneuro.ds003626.v2.1.2"` verbatim. **The
> S3 bucket serves only the LATEST version** — to obtain v1.0.0 you need
> `datalad install https://github.com/OpenNeuroDatasets/ds003626.git` and a
> checkout of the `1.0.0` tag. Fetching v1.0.0 proved unnecessary: `split_hash`
> reproduces the frozen pre-refactor splits exactly on v2.1.2 once the class
> codes are normalised (parity gate §4.4, 2026-08-18).
>
> The order is identical; only the base changed. Confirmed against the authors'
> own `standardize_labels` (`N-Nieto/Inner_Speech_Dataset`,
> `Python_Processing/lib/events_analysis.py`), which maps the trial markers
> `31 "Arriba" -> 0, 32 "Abajo" -> 1, 33 "Derecha" -> 2, 34 "Izquierda" -> 3`
> against the older `31..34 -> 1..4`. **Class identity is preserved, not just the
> count** — a permutation would have left every accuracy metric untouched while
> destroying the S6 axis contrast, so this was checked rather than assumed.
>
> **Why it matters.** The loader filtered on `classes=(1,2,3,4)`. Against the
> newer release that silently dropped class 0 and kept exactly 75% of every
> condition — 846 instead of 1128, 1677 instead of 2236, 1707 instead of 2276 —
> turning the 4-class task into a 3-class one with nothing raised. Handled by
> `normalize_class_codes` in `src/dataio/inner_speech_derivatives_loader.py`,
> which normalises both encodings onto the 1–4 convention and RAISES on anything
> else. It is applied at all three read sites: the loader, the EMG join in
> `scripts/build_cache.py`, and `scripts/build_exg_cache.py`.
> `tests/test_class_codes.py` is the regression test.
>
> ~~Still unfixed: `scripts/inventory_datasets.py` (lines 222, 541) filters raw
> class codes.~~ **Resolved — verified 2026-08-19.** Both sites now read
> `cls = normalize_class_codes(ev[:, 1])` immediately before filtering on
> `[1, 2, 3, 4]`, so the filter is applied to normalised codes and is correct.
> The sites have drifted to lines 228 and 551. There are now **four** read
> sites, not three; a fifth would still be a bug.
>
> This is a hazard for the wider literature, like the condition swap in §1.1:
> any pipeline written against v1.0.0 and re-run on v2.1.x loses a quarter of its
> trials and one entire class, without error.

### 1.3 The truncated-BDF history — why we do not use the raw data

The `data/raw/inner_speech/` BDF download is broken. Files range 0.5 MB–660 MB where all
should be ~650 MB; `sub-06_ses-01` contains **1.0 second** of EEG (1024 samples) against
~1585 s expected. This — not bad subjects — is why the old pipeline dropped
sub-04/06/07 and recovered only 360 of 1128 trials.

Switching to the derivatives took the usable data from **360 trials / 7 subjects to
3364 trials / 10 subjects (9.3x)**.

### 1.4 Analysis windows

Trial structure within the −0.5 to 4.0 s epoch:

| window | interval | what it is |
|---|---|---|
| `cue` | 0.0 – 0.5 s | visual arrow shown — **control** |
| `action` | 1.0 – 3.5 s | speech production / imagery — the real signal |
| `full` | −0.5 – 4.0 s | whole epoch as stored |
| `early` | 0.0 – 1.0 s | cue + onset of action |

**The cue-window control is a key contribution.** The classes are arrow-cued, so a short
post-cue window decodes arrow orientation via the visual evoked potential, not speech. A
genuine speech result must show action >> cue. Almost nobody in this literature runs
this control; it comes free from the derivatives window.

Old runs used `tmin=-0.2, tmax=0.6`, which captures only the visual cue. Any number from
those runs is a cue result, not a speech result.

### 1.5 Stimulus words — no duration or stress confound

All four Spanish words are **trisyllabic and paroxytone**: a-rri-ba, a-ba-jo, de-re-cha,
iz-quier-da ("ie" is a diphthong, so *izquierda* is three syllables, not four).

Confirmed against the protocol rather than by inspection: the stimulation code allots a
fixed `T_Imaginacion = 2.5 s` per trial regardless of which word is cued, so there is no
per-word duration difference by construction.

| class | Spanish | English gloss |
|---|---|---|
| 1 | arriba | up |
| 2 | abajo | down |
| 3 | derecha | right |
| 4 | izquierda | left |

The English up/down/right/left is a **gloss, not the stimulus**. `TrialIndex.prompt`
(stage S0) must carry the Spanish.

### 1.6 Class × condition balance

Perfectly balanced — no class is differentially represented across conditions:

| class | cond 0 (pron) | cond 1 (inner) | cond 2 (vis) |
|---|---|---|---|
| 1 = up / arriba | 282 | 559 | 569 |
| 2 = down / abajo | 282 | 559 | 569 |
| 3 = right / derecha | 282 | 559 | 569 |
| 4 = left / izquierda | 282 | 559 | 569 |
| **TOTAL** | **1128** | **2236** | **2276** |

Two sessions deviate in per-condition counts (sub-03 ses-01 at 1:1:3, sub-03 ses-03 at
1:3:1). The contiguous block *sequence* is `(0, 1, 2)` in all 30 sessions regardless, so
this does not affect the identification — but it may matter for sub-03's per-session
analyses.

### 1.7 Cognitive-control trials are NOT in our epochs

Verified two independent ways. They are event codes 17 (question) and 61–64 (answers),
and `add_condition_tag` filters `events.dat` down to class tags 31–34 only, so they are
not rows in the file our loader reads. Independently, the minimum inter-trial onset
interval across all 5610 gaps is **6.199 s** against a 4.5 s epoch.

### 1.8 EMG rejection flags — 115 trials we have been training on

The authors' EMG rejection flags live in the derivatives' `report.pkl` but were **never
dropped from `eeg-epo.fif`** — every session still has exactly 200 epochs. 115 flagged
trials (72 inner, 43 visualized) are in our training data. Handled by `--drop_emg_flagged`
in stage S0.

**The pronounced condition was deliberately excluded from the authors' EMG control**, so
it carries 0 flags and its contamination is *unmeasured*, not absent:

```python
# Python_Processing/lib/EMG_Control.py
# Trials of Pronounced condition are excluded in the EMG control
Pronunced_id = 0
```

This is why the 0.342 overt positive control needs the S2 C8 validation before it
validates anything.

### 1.9 Label encoding

Labels are encoded `condition * 10 + class`, so conditions coexist in one array for
cross-paradigm work:

- pronounced (cond 0): `1, 2, 3, 4`
- inner (cond 1): `11, 12, 13, 14`
- visualized (cond 2): `21, 22, 23, 24`

Direction is recovered as `y - 1` for `y < 10`, else `y - 11`.

---

## 2. KaraOne (Zhao & Rudzicz 2015)

14 subjects, 1 session each, 62 channels, 1000 Hz. Converted to BIDS at
`data/bids/karaone/`. **11 prompts**: 4 words + 7 phonemes.

### 2.1 Prompt codes — imagined 1–11, spoken 101–111

Codes are assigned by position in `sorted(WORDS + PHONEMES)`, so the phonemes come
first alphabetically. This ordering is easy to get wrong by assuming words come first —
they do not.

| imagined | spoken | prompt | type |
|---|---|---|---|
| 1 | 101 | `/diy/` | phoneme |
| 2 | 102 | `/iy/` | phoneme |
| 3 | 103 | `/m/` | phoneme |
| 4 | 104 | `/n/` | phoneme |
| 5 | 105 | `/piy/` | phoneme |
| 6 | 106 | `/tiy/` | phoneme |
| 7 | 107 | `/uw/` | phoneme |
| 8 | 108 | `gnaw` | word |
| 9 | 109 | `knew` | word |
| 10 | 110 | `pat` | word |
| 11 | 111 | `pot` | word |

Corroborated by the built cache manifest for the 4-word task, whose `class_names` are
`{gnaw: 8, knew: 9, pat: 10, pot: 11}`.

~~Spoken codes are **pre-thinking overt speech**.~~ **CORRECTED 2026-10-01: the
"spoken" codes are NOT speech.** They mark `speaking_inds[2i]`, the rigid 2.00 s
segment between rest and imagery. The authors' trial structure
(cs.toronto.edu/~complingweb/data/karaOne/karaOne.html) is rest -> stimulus (text +
audio) ending in "a 2-second period in which the participant moved their
articulators into position" -> 5 s imagined speech -> speaking aloud, so this segment
is the **pre-imagery interval** (prompt perception + articulator positioning). The
real utterance is the variable-length `speaking_inds[2i+1]`, never cached. Papers A1
(§4.2) and A2 now use "pre-imagery interval"; first flagged as unresolved in
`result_logs/karaone_segment_diagnostic.md` (2026-07-31).

The even/odd alternation also breaks in three subjects, checked against
`epoch_inds.mat` for all 14: **MM20** — 40 even entries duplicate earlier onsets
(why MNE refuses to epoch it; excluded); **MM15** (20 trials) and **MM16** (118 of 132)
— from some point the list is offset by one, so `speaking_inds[2i]` is trial i-1's
spoken RESPONSE carrying trial i's prompt. That is 138 of the 1,781 trials in the
13-subject "spoken" caches (90 of 1,133 phoneme trials, 7.9%); 119 of the 138 carry a
wrong prompt. Taken directly as the clearing-offset -> thinking-onset gap (as
`scripts/build_karaone_engagement_cache.py` does), the pre-imagery interval is
clean for all 14 subjects.

### 2.2 Intervals

- Thinking (imagined) interval: **4.985 s median**
- Spoken: ~2.0 s
- `clearing_inds` rest periods — these are what Route B (speech-vs-rest) uses.

### 2.3 Trial counts

696 trials in the 4-class imagined-words cache across 14 subjects (~12 per class per
subject — the binding constraint). The full 11-prompt inventory is what the KaraOne
literature actually reports, as binary phonological contrasts rather than 4-class words.

### 2.3b The SPOKEN caches, and the 45 Hz ceiling that no longer holds

Built in S17 (2026-08-19). All 13 subjects with usable spoken data, 1,133 trials
(`sub-MM20` has none). Every cache stores **68 channels**, not 62 — see §2.6.

| cache key | window | sfreq | band | size | why it exists |
|---|---|---|---|---|---|
| `karaone_spoken_phonemes_t0.0-2.0_128.0hz_1.0-45.0` | 0–2.0 s | 128 | 1–45 | 70 MB | the audited S17 baseline |
| `karaone_spoken_phonemes_t-1.5-3.5_128.0hz_1.0-45.0` | −1.5–3.5 s | 128 | 1–45 | 174 MB | **filter context.** A 1 Hz high-pass needs ~3.3 s of signal, so band-limiting a 2.0 s epoch distorts it — silently, and differently per band. S17's V1 band cells filter this wide epoch and crop back to 0–2.0 s. `s17_spoken_validation.assert_wide_cache_matches` proves the crop reproduces the cache above to float32 rounding |
| `karaone_spoken_phonemes_t0.0-2.0_512.0hz_1.0-200.0` | 0–2.0 s | 512 | 1–200 | 277 MB | **the only cache in this project that reaches above 45 Hz** |
| `karaone_spoken_all_t0.0-2.0_128.0hz_1.0-45.0` | 0–2.0 s | 128 | 1–45 | 109 MB | all 11 prompts |

> **SUPERSEDED FOR NEW WORK, 2026-10-05.** The four `karaone_spoken_*` caches above
> take their windows from the faulty `speaking_inds[2i]` (§2.1). They are kept so the
> 19 August record reproduces, but every paper result now uses the rebuilt
> `karaone_preimagery_{phonemes,all}_*` caches from
> `scripts/build_karaone_preimagery_cache.py`: windows start at `clearing_inds[i][1]`,
> all **14** subjects, a trial is kept only if its rest-to-imagery gap exceeds 2.0 s
> (43 of 1,913 dropped), leaving **1,186** phoneme / **1,870** all-prompt trials.
> `--verify` proved the builder bit-identical to the old cache on the old onsets
> (MM05, P02). Run the battery with `s17_spoken_validation.py --source preimagery`
> (`scripts/run_preimagery_battery.ps1` launches it detached). On the clean data the
> within-subject frequency profile still rises into 45–100 Hz, but the
> peripheral-over-central gradient reversed and the S17 verdict is **MIXED**, not
> MUSCULAR.

> **The claim "every cache is 1–45 Hz at 128 Hz, so nothing above 45 Hz has ever
> been examined in this project" was true until 2026-08-19 and is now FALSE.**
> It appears in the S17 stage prompt and was accurate when written. The 512 Hz
> cache above was built to answer it, and 45–100 Hz turned out to carry the
> largest single effect in the S17 battery (0.2061 within-subject) — which is
> what indicted KaraOne spoken as muscular rather than neural.

Two things to know before using the 512 Hz cache. The loader notches **60 Hz
only**, not its harmonics, so 120 Hz and 180 Hz line noise are present in the
1–200 Hz passband; S17 therefore stops at 100 Hz. And band-limiting there uses
brick-wall rFFT masking on the 2.0 s epoch, which has no filter-length
constraint but does wrap circularly — applied identically to every band, so an
internal comparison is fair while a comparison against the 128 Hz wide-epoch
cells is not.

### 2.4 The designed phonological contrasts

KaraOne's 11 prompts are built as minimal pairs. These, not 4-class words, are the
contrasts the literature reports (Zhao & Rudzicz 2015; Saha et al. 2019): ±nasal,
±bilabial, ±/iy/, ±/uw/, and C/V. Groupings are taken from Zhao & Rudzicz (2015)
ICASSP, doi:10.1109/ICASSP.2015.7178118 — see `configs/tasks.py` after stage S0.

### 2.5 Route B confound — read before quoting the 0.88–0.96 number

`rest = clearing_inds` and `speech = thinking_inds` come from the **same continuous
recording**, with rest systematically preceding imagined speech in each trial. The
contrast is therefore confounded with time-in-trial and slow drift, post-stimulus evoked
activity and alpha rebound, EMG/EOG differences, and epoch position/length. Controls are
in stage S2.

### 2.6 The caches store 68 channels, not 62 — six of them are not cortical

KaraOne is documented as 62 EEG channels. The recording carries **68**, because
`mne.pick_types(eeg=True)` sweeps up six electrodes the `.cnt` header types as
`eeg` but which are not cortical recording sites:

| channel | what it is |
|---|---|
| `M1`, `M2` | mastoid reference sites |
| `VEO`, `HEO` | vertical / horizontal electro-oculogram |
| `EKG` | electrocardiogram |
| `EMG` | **electromyogram — a dedicated muscle channel** |

The full 68-name order is frozen in `src/preprocessing/channels.py`, reconstructed
by replaying the pick against every locally available `.cnt` (seven subjects, all
producing an identical order) and corroborated by the BIDS export.

**Selecting a channel subset is not enough to exclude the others.** The caches
were built with a common average reference over all 68, so every stored channel
is `orig_i − mean_68(orig)` and each dropped channel's signal is still present in
the kept ones at −1/68 amplitude. Re-referencing the subset to its own mean
cancels that term exactly. Use `select_channels(X, "scalp", rereference=True)`;
`rereference=False` answers the different question of what a naive column
selection would have given.

This is not a fine point. J2 measured the EMG channel alone carrying **98.3% of
the above-chance accuracy of all 68** on the Route B state contrast, where all-68
gave 0.9802 and scalp+re-reference gave 0.6515. And the two S17 runs under audit
had both been produced with `--channels all` on overt speech.

`src/preprocessing/karaone_rois.py` (S17) adds named ROIs on this montage: a
21-channel frontocentral/central speech-motor strip and a 22-channel
peripheral/temporal rim — near-matched in count deliberately, so a
central-vs-peripheral comparison is not confounded with model capacity — plus
the EMG and ocular artifact ROIs.

---

## 3. ds006104 — "articulation and coarticulation" (Moreira et al., OpenNeuro)

Ingested in S18 (2026-08-19). **Read §3.2 before designing any contrast on this
dataset** — two of the obvious ones are perfectly confounded.

### 3.1 What it is, and what this project's notes wrongly said it was

| the notes said | the data say |
|---|---|
| "listening **+ overt repetition**" | **No production of any kind.** Exactly two event types exist across all 24 subjects: `stimulus` (14,630) and `TMS` (14,630). The task is phoneme **discrimination** — listen, then button-press. |
| *(silent)* | **Every trial carries TMS**, paired-pulse at 110% of resting motor threshold, fired a median **50 ms** (p99 144 ms) before the auditory stimulus. |
| "~440–480 and ~920 trials/participant" | Study 1 ~476–479 ✓. Study 2 is **~470–673**, not ~920. |

Both `docs/ANALYSIS_PLAN.md` S18 and the project memory carried the
"overt repetition" description. It is wrong and is corrected here.

| | value |
|---|---|
| subjects | **24** — Study 1 `sub-P01..P08` (2019, `ses-01`); Study 2 `sub-S01..S16` (2021, `ses-02`) |
| tasks | Study 1: `phonemes` only. Study 2: `Words`, `phonemes`, `singlephoneme` |
| sampling | **2000 Hz**, reference **CPz**, line 60 Hz |
| channels | **61 EEG**, standard 10-10, **identical montage in both cohorts** |
| stimuli | consonants /b p d t s z/, vowels /a e i o u/, CV/VC pairs, real words and pseudowords |
| TMS targets | `lip`, `tongue`, `BA44` (Broca), `BA06`, each with a matched `control_*` |
| raw size | ~47 GB of EDF (90 GB including `sourcedata/` + `derivatives/`) |

**The EDF carries 62 channels, not the 61 in `channels.tsv`** — a `Status`
trigger channel is appended. Drop it explicitly. This is KaraOne's "68 not 62"
trap (§2.6) in milder form. There are **no EOG/EMG/EKG channels**, so the
artifact-channel controls that decided S2 C8 and S17 are not available here;
the `control_*` TMS conditions replace them.

### 3.2 The two traps, and the contrasts they rule out

**The linguistic label is not on the stimulus row.** `place`, `manner`,
`voicing` and `category` are `n/a` on all 14,630 stimulus rows and populated
only on the **TMS row immediately preceding** each one. Phoneme identity
(`phoneme1..3`) is the other way round — on the stimulus row. Every trial is
therefore a join of two rows. The join is positional and holds exactly (14,630
stimulus rows preceded by a TMS row, 0 not), but
`src/dataio/ds006104_events.py` asserts it per file rather than trusting that.

**TMS target is confounded with two obvious contrasts.** Active (lip/tongue)
versus control stimulation, over all 24 subjects:

| axis | class | n | active TMS | usable? |
|---|---|---|---|---|
| place | alveolar | 5936 | 52.8% | ✔ |
| place | bilabial | 3476 | 55.1% | ✔ |
| place | vowels | 1525 | **0.0%** | ✘ |
| manner | stop | 8802 | 57.4% | ✔ |
| manner | fricative | 610 | **0.0%** | ✘ |
| voicing | no | 5676 | 55.2% | ✔ |
| voicing | yes | 3736 | 51.4% | ✔ |

So **consonant-vs-vowel — the contrast the S18 prompt suggests starting with —
and stop-vs-fricative are each perfectly confounded with whether motor cortex
was stimulated.** A decoder above chance on either would be reading a TMS
artifact and would look exactly like a positive result: the S2 C8 failure mode
with a different generator. `LABEL_AXES` raises on those axes rather than
returning labels.

**Use `place` (bilabial vs alveolar)** as the primary: both consonants, ~9,400
trials, 2.3 points of imbalance. `voicing` is second at 3.8 points. Restricting
to `control_*` trials removes the question entirely and still leaves ~4,400
trials. Report `tms_balance()` beside any result — a contrast whose classes
differ in stimulation rate is partly a stimulation contrast.

### 3.3 NUL bytes

48 of the events files contain NUL bytes and raise
`_csv.Error: line contains NUL` in a bare `csv.reader`. Stripped on read.

---

## 4. Cross-dataset note

**The three corpora share no classes, and are never pooled or merged.** Each is a
separate instrument: the same protocols, decoders and S1 statistics are run on each
one independently and reported separately. ds003626 decodes four Spanish direction
words, KaraOne eleven English prompts, ds006104 perceived phoneme features — a
classifier cannot transfer between them even in principle, so any cross-dataset work
must be representation transfer (pretrain the encoder on A, fresh head on B), never
classifier transfer.

"Cross-dataset" therefore appears in this project in exactly two senses, neither of
them a merged training set: the PROTOCOL.md **tripwire** (cross-dataset transfer >=
within-dataset LOSO indicates a leak) and **S2B Gate 3** external replication (does
the same effect reappear on other data).

Within ds003626, inner ↔ pronounced transfer is cleaner than anything cross-dataset —
same subjects, same session, same electrodes.

---

## 5. Environment hazard — the project lives inside iCloud Drive

Recorded in `HANDOFF.md` on 2026-07-18 and **still unresolved**. Measured import times
at 0% CPU (pure iCloud download I/O):

```
numpy 0.1s | sklearn 311.7s | mne 0.0s | torch 765.8s | total 17:58
```

`brctl status` confirmed active downloaders on `.venv_eeg/` and the `.fif` files.

Two failures have since followed from this, both found in S0-PRE-B: the repo's `.git`
directory was destroyed (empty directories with sync-conflict ` 2` suffixes, zero
objects), and a set of files are now iCloud-evicted and unreadable — including
`result_logs/summary.csv`. See **`docs/ICLOUD_DATALESS.md`**.

The caches at `~/eeg_cache/` are outside `~/Documents` and are unaffected.

Moving the project out of `~/Documents` remains a pending decision.
