# Route B decode verdict — does the 0.881 survive the channel audit?

**2026-08-02. Nine logged decode runs. No cache was modified.**

Companion to `result_logs/route_b_channel_audit.md`, which established the problem
read-only. This document runs the decoders that settle it.

---

## VERDICT

**PARTIAL — and the headline as currently written is not reportable.**

Both sides carry signal, so this is neither the clean SURVIVES nor the clean VOID the
audit anticipated:

- **The non-scalp channels alone reproduce and exceed the headline.** A *single*
  non-cortical channel, `EMG`, decodes speech-vs-rest at **0.9210** (EEGNet) and
  **0.9718** (band-power) against the 0.8808 headline. It needs no cortex.
- **The scalp, once decontaminated, still carries real signal** — but far less:
  **0.6515**, against a 0.514 threshold, 12/14 subjects, Wilcoxon *p* = 0.00074,
  95% CI [0.612, 0.694].

Measured within one instrument, so the comparison is like-for-like: of the
band-power decoder's above-chance accuracy on all 68 channels (+0.4802), the
`EMG` channel alone delivers **98.3%** and the re-referenced scalp delivers
**31.5%**.

**The honest headline number is ~0.65, not 0.881** — and it must be described as
scalp-only with the re-reference stated as part of the method. The 0.8808 figure
cannot be presented as EEG-based speech-state decoding, because a number fully
reproduced by one non-cortical electrode is not evidence about cortex. This
conclusion does not depend on any pending cell.

**There is a real result underneath.** Speech-vs-rest does decode from scalp EEG
across unseen subjects at ~0.65, significantly above chance at the group level.
That is a defensible finding, in line with what this contrast should give, and it
is stronger for having survived its most likely artifact explanation. It is simply
not a 0.88–0.96 finding.

---

## 1. The cells

All LOSO, 14 subjects, n_test 3826, chance 0.500, pooled binomial threshold 0.514
(Combrisson & Jerbi 2015, exact). Statistics from `src/eval/stats.py`; CIs are BCa
bootstrap over subjects, 10,000 resamples.

### 1a. EEGNet — settings identical to the headline run

Every setting matched to `20260728_115049_eegnet_karaone_LOSO`: epochs 100,
patience 8, batch 32, lr 1e-3, wd 1e-4, dropout 0.3, F1 8, D 2, kern_length 64,
val_frac 0.2. That run carried no shuffle control, so none was added here.

| cell | channels | acc | SD | thr | subj ≥ thr | Wilcoxon p | 95% CI |
|---|---|---|---|---|---|---|---|
| baseline | all 68, as logged | **0.8808** | 0.138 | 0.514 | 14/14 | 0.00048 | [0.796, 0.943] |
| **2b** | scalp (62) + re-reference | *pending — see §5* | | | | | |
| **3** | the 6 non-scalp alone | **0.8333** | 0.166 | 0.514 | 13/14 | 0.00073 | [0.734, 0.909] |
| 2a | scalp (62), as stored | *pending — see §5* | | | | | |
| **3b** | **`EMG` alone (1 ch)** | **0.9210** | 0.097 | 0.514 | 14/14 | 0.00049 | [0.850, 0.960] |

### 1b. Band-power decoder — one instrument across all five subsets

Log power per channel in each of the six bands of `docs/RESCUE_PLAN_v2.md` §3.3
(1–4, 4–8, 8–13, 13–20, 20–30, 30–45 Hz) over the full 4 s epoch → StandardScaler →
L2 logistic regression, C = 0.1. Nothing tuned against the outcome: the bands are
the plan's, the window is the cache's own, and C is the value the S2-SYN sweep
already used. No model selection, so no validation set and no route to select on
test.

| cell | channels | acc | SD | thr | subj ≥ thr | Wilcoxon p | 95% CI |
|---|---|---|---|---|---|---|---|
| base-bp | all 68 | **0.9802** | 0.031 | 0.514 | 14/14 | 0.00048 | [0.950, 0.991] |
| **2b-bp** | **scalp (62) + re-reference** | **0.6515** | 0.078 | 0.514 | 12/14 | 0.00074 | [0.612, 0.694] |
| 2a-bp | scalp (62), as stored | 0.6781 | 0.160 | 0.514 | 8/14 | 0.00286 | [0.597, 0.764] |
| 3-bp | the 6 non-scalp alone | 0.9775 | 0.045 | 0.514 | 14/14 | 0.00048 | [0.929, 0.991] |
| 3b-bp | **`EMG` alone (1 ch)** | 0.9718 | 0.064 | 0.514 | 14/14 | 0.00034 | [0.902, 0.990] |

**Why this panel exists, beyond the EEGNet blindness control.** The EEGNet cells are
not comparable *to each other*. EEGNet early-stops after roughly 15 epochs where the
`EMG` channel makes the task trivial, and runs the full 100 where it does not, so its
cells differ in training length as well as in channels. One instrument across all
five subsets removes that confound and is what §2's attribution arithmetic uses.

---

## 2. Attribution

Fractions are of above-chance accuracy, within the band-power instrument, so the
denominator is that instrument's own all-68 result (0.9802, i.e. +0.4802):

| subset | acc | above chance | share of all-68 |
|---|---|---|---|
| all 68 | 0.9802 | +0.4802 | 100% |
| 6 non-scalp | 0.9775 | +0.4775 | **99.4%** |
| **`EMG` alone** | 0.9718 | +0.4718 | **98.3%** |
| scalp, as stored | 0.6781 | +0.1781 | 37.1% |
| **scalp + re-reference** | 0.6515 | +0.1515 | **31.5%** |

**One channel is 98.3% of the result.** The other five non-cortical channels add
essentially nothing on top of it (99.4% vs 98.3%), and under EEGNet the six-channel
set is actually *worse* than `EMG` alone (0.8333 vs 0.9210) — the other five are
contributing noise. This is one electrode, not a diffuse peripheral artifact, which
matches the audit's finding of *d* = 10.5 on that channel against 0.379 for the best
scalp channel.

---

## 3. Two things that complicate the simple story

### 3a. The re-reference matters much less than expected — under this decoder

The audit predicted that scalp-as-stored would be badly contaminated, because the
68-channel CAR spread `EMG` into every scalp channel. Under band power the two scalp
cells differ by only 0.027 (0.6781 vs 0.6515).

That is consistent with the audit rather than contrary to it, and the reason is in
its own numbers. The CAR contribution is *additive* at −1/68 amplitude, and the audit
measured its effect as large on per-trial **mean amplitude** (scalp *d* = 2.826,
dropping to 0.138 after re-referencing) but small on **log power** (scalp median
*d* = 0.186). Band-power features read the quantity the contamination barely moves.

The consequence is a caution, not a reassurance: **the re-reference is expected to
matter much more for EEGNet**, which reads amplitude and waveform shape directly.
That is precisely the pending cell. Do not generalize the 0.027 gap here to EEGNet.

Note also that 2a-bp clears the threshold in only **8/14** subjects against 2b-bp's
12/14, with more than double the SD (0.160 vs 0.078) — naive channel-dropping is
noisier and less consistent across subjects, not merely slightly higher.

### 3b. What the ~0.65 does and does not establish

The scalp-only number is significantly above chance and is a real effect. It is
**not** yet established as cortical. Two confounds survive this analysis:

1. **Volume-conducted myogenic or ocular activity picked up at genuine scalp
   electrodes.** Removing the six extra columns and re-referencing removes those
   *channels*; it does not remove facial or neck activity that real scalp electrodes
   record directly.
2. **The time-in-trial confound**, untouched here: `rest = clearing_inds` precedes
   `speech = thinking_inds` in the same continuous recording.

The controls that would settle these are already specified as S2 C1–C7 — in
particular the band-limited decode (C1, is the scalp signal in 8–30 Hz ERD or in
30–45 Hz?) and the time-shift control (C4). **The ~0.65 should be reported with those
controls pending, not as a clean cortical result.**

> **RESOLVED, 2026-08-02 (second revision)** — `result_logs/route_b_c1_c4.md`.
> Both confounds have now been addressed at full power on 14 subjects.
>
> Confound (1), myogenic/ocular: **not supported.** C1 puts the effect at
> 8–13 Hz (0.6403) and makes 30–45 Hz the weakest of six bands (0.5719, 7/14);
> C3 costs it only 0.0129.
>
> Confound (2), time-in-trial: **addressed, with a residual.** Re-extracting
> both windows so each sits flush against the prompt retains 0.6097 (11/14,
> *p* = 0.0001). A speech-free position control does decode at 0.6098, so the
> confound is real — but it peaks below 4 Hz while the time-matched speech
> contrast peaks at 8–13 Hz, and in the mu/alpha band the contrast exceeds the
> null. Two separable effects, not one.
>
> An **earlier revision of this note said C4 did not pass.** That rested on a
> 4-subject run in which the time-matched cell fell to 0.5114; the ten
> additional subjects raised it to 0.6097 and the collapse did not replicate.
> §6 carries the current wording; §4f of the controls document keeps the
> superseded figures. The paragraph above is left as originally written.

---

## 4. The EEGNet-blindness caveat, discharged

S2-SYN (`result_logs/synthetic_floor.md`) established that EEGNet is blind to
band-power effects on these pipelines, so an EEGNet null on the scalp would have been
ambiguous between "no scalp signal" and "no scalp signal EEGNet can see". The
band-power decoder was run for exactly that reason.

It did not come back null: **0.6515 on the re-referenced scalp**, from the instrument
that provably detects a 0.54 µV injected desynchronization in these recordings. The
ambiguity therefore does not arise — scalp signal exists and is measured. The caveat
is discharged in the direction that favours the project.

---

## 5. What is still pending, and why

| cell | status | why it is not here |
|---|---|---|
| 2b EEGNet | **running** | see below |
| 2a EEGNet | not run | same cost profile as 2b; attribution only, and 2a-bp already covers the question |

The first attempt at 2b EEGNet was killed after 118 minutes without completing a
single fold. The cause was diagnosed and is not a property of the cell: the machine
was thrashing, with **14.5 GB of 15.4 GB swap in use and 16 MB of free pages**, while
three jobs competed. Freeing memory dropped the band-power baseline's runtime from
447 s to 134 s on identical work, confirming it. The cell was relaunched with the
machine to itself and is expected to take several hours, because with no easily
learnable channel it runs the full 100 epochs per fold where the contaminated cells
early-stopped at roughly 15.

**Nothing in the verdict depends on it.** It refines the scalp-only number under the
headline's own decoder; it cannot revive the 0.881, which cell 3b already accounts
for in full.

---

## 6. What to report

**Updated 2026-08-02, second revision. All three controls have now run at full
power on 14 subjects — see `result_logs/route_b_c1_c4.md`. The first C4 pass ran
on 4 subjects and its verdict did NOT survive the added ten; its figures are
superseded and are retained in §4f of that document.**

| control | question | outcome |
|---|---|---|
| **C1** band-limited | is it muscle? is it drift? | **PASS** — peak 8–13 Hz (0.6403, 12/14); weakest 30–45 Hz (0.5719, 7/14); 1–4 Hz second-weakest |
| **C3** drift | does it survive a 4 Hz high-pass + per-trial detrend? | **PASS** — 0.6386, costing 0.0129 |
| **C4** time-shift | is it position in the trial? | **PASS, QUALIFIED** — the contrast survives time matching at 0.6097 (11/14, *p* = 0.0001); a real position effect of similar aggregate size exists but is spectrally distinct |

The re-extraction gate was met first: re-extracting the cached window positions
for all 14 subjects from the `.cnt` files reproduces the baseline
**bit-identically** (0.6514916063580186; all 14 per-subject accuracies and trial
counts equal), so the C4 cells are comparable to the 0.6515 directly.

Recommended wording, safe to use today:

> Speech-attempt vs rest decoded across unseen subjects (LOSO) at **0.65**
> (95% CI [0.61, 0.69], 12/14 subjects above their binomial significance
> threshold, Wilcoxon *p* = 0.0007) from the 62 scalp EEG channels,
> re-referenced to the scalp mean. An earlier figure of 0.88 was obtained with
> six non-cortical channels present in the recording; a single such channel
> reproduces that figure on its own (0.97), so it is reported here as an
> artifact control rather than as a decoding result. Band-limited decoding
> places the surviving effect in **8–13 Hz** (0.640) and shows it weakest in
> 30–45 Hz (0.572), and it loses only 0.013 under a 4 Hz high-pass with
> per-trial detrending — so it is explained by neither myogenic activity nor
> slow drift. Re-extracting both windows from the continuous recording so each
> sits flush against the prompt, the closest temporal match the paradigm
> permits, retains **0.61** (11/14 subjects, *p* = 0.0001). A speech-free
> control contrasting two *rest* windows at different trial positions also
> decodes, at 0.61, so time-in-trial is a real effect; but it is spectrally
> distinct, peaking below 4 Hz (0.609) where the time-matched speech contrast
> peaks at 8–13 Hz (0.599).

Do **not** write, in any form:

- "EEG-based speech-state decoding at 0.88–0.96"
- "the artifact controls all passed" without stating that a real time-in-trial
  effect of comparable aggregate size exists, and that it was separated from the
  speech contrast spectrally rather than by accuracy
- the superseded 4-subject C4 figures, in particular the 0.5114 "collapses to
  chance" result, which does not replicate at 14 subjects
- any claim that the surviving mu/alpha effect is specifically covert
  articulation rather than post-stimulus alpha rebound — C4 cannot separate
  those, and S10's time-resolved analysis is what would

**What changed from the underpowered pass, and why.** With 4 subjects LOSO
trains on 3, which cost 0.0843 of anchor accuracy. At that power the
time-matched cell read 0.5114, below its own threshold, and the honest reading
was that the contrast collapsed. At 14 subjects it reads **0.6097** — the
collapse was an artifact of training-set size, not a property of the contrast.
What did replicate, and grew, is the spectral dissociation between the speech
contrast (8–13 Hz) and the position null (1–4 Hz), which was the only argument
keeping the result alive at 4 subjects and is now the main one supporting it.

## 7. Provenance

Cache `karaone_speech-vs-rest_4.0s_128.0hz_1.0-45.0`,
sha256 `a1a8635b7f981fd4…`, all 14 subjects, unmodified.
Splits from `src/eval/protocols.py` with `assert_split_valid` before every fit.
Statistics from `src/eval/stats.py` (exact binomial, BCa bootstrap).
Collector: `scripts/make_route_b_verdict.py` → `result_logs/route_b_decode_cells.json`.

| cell | run_id | model | n_ch |
|---|---|---|---|
| baseline | `20260728_115049_eegnet_karaone_LOSO` | eegnet | 68 |
| 3 | `20260802_010719_eegnet_karaone_route_b_LOSO` | eegnet | 6 |
| 3b | `20260802_015809_eegnet_karaone_route_b_LOSO` | eegnet | 1 |
| base-bp | `20260802_030642_bandpower_lr_karaone_route_b_LOSO` | bandpower_lr | 68 |
| 2b-bp | `20260802_030314_bandpower_lr_karaone_route_b_LOSO` | bandpower_lr | 62 |
| 2a-bp | `20260802_030707_bandpower_lr_karaone_route_b_LOSO` | bandpower_lr | 62 |
| 3-bp | `20260802_030711_bandpower_lr_karaone_route_b_LOSO` | bandpower_lr | 6 |
| 3b-bp | `20260802_030714_bandpower_lr_karaone_route_b_LOSO` | bandpower_lr | 1 |

**A collector bug found and fixed during this stage, recorded because it nearly
corrupted the table.** `"cell 3"` is a prefix of `"cell 3b"`, so substring matching on
run notes resolved cell 3 to the 3b run whenever 3b was newer, and briefly reported
the one-channel result as the six-channel one. Markers now terminate on punctuation
(`"cell 3:"`), and every row above was cross-checked against a distinct run_id and
channel count.

### Per-subject accuracies

Bold = clears that subject's own binomial threshold at its own fold n.

| subject | baseline | 3 | 3b | base-bp | 2b-bp | 2a-bp | 3-bp | 3b-bp |
|---|---|---|---|---|---|---|---|---|
| MM05 | **0.985** | **0.921** | **0.985** | **0.988** | **0.609** | 0.491 | **0.988** | **0.988** |
| MM08 | **0.725** | **0.592** | **0.664** | **0.996** | **0.656** | **0.752** | **0.996** | **0.992** |
| MM09 | **0.602** | **0.602** | **0.962** | **0.985** | **0.587** | 0.492 | **0.989** | **0.985** |
| MM10 | **0.830** | **0.830** | **0.985** | **0.989** | **0.652** | **0.758** | **0.985** | **0.989** |
| MM11 | **0.985** | **0.970** | **0.989** | **0.996** | **0.644** | **0.750** | **0.992** | **0.989** |
| MM12 | **0.992** | 0.500 | **0.989** | **0.989** | 0.500 | 0.496 | **0.989** | **0.989** |
| MM14 | **0.735** | **0.674** | **0.758** | **0.947** | **0.621** | 0.538 | **0.973** | **0.989** |
| MM15 | **0.652** | **0.845** | **0.833** | **0.879** | **0.689** | 0.504 | **0.818** | **0.742** |
| MM16 | **0.970** | **0.985** | **0.913** | **0.989** | **0.788** | **0.905** | **0.989** | **0.989** |
| MM18 | **0.977** | **0.996** | **0.973** | **0.996** | **0.667** | **0.811** | **0.996** | **0.989** |
| MM19 | **0.996** | **0.970** | **0.920** | **0.992** | **0.795** | **0.924** | **0.992** | **0.989** |
| MM20 | **0.905** | **0.826** | **0.992** | **0.981** | 0.549 | 0.519 | **0.985** | **0.989** |
| MM21 | **0.992** | **0.992** | **0.973** | **0.996** | **0.648** | **0.860** | **0.992** | **0.989** |
| P02 | **0.985** | **0.964** | **0.958** | **1.000** | **0.715** | **0.694** | **1.000** | **1.000** |

Subject MM12 is worth noting: it sits at exactly 0.500 on both scalp cells and on the
EEGNet non-scalp cell (macro-F1 0.333, a single-class collapse) while reaching 0.989
on `EMG` alone. For that subject the entire result is the one channel.
