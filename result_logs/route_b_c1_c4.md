# Route B controls C1, C3 and C4 — is the 0.6515 scalp result cortical?

**2026-08-02. 40 control cells over 66 logged runs, band-power decoder only.
No cache was modified.**

Companion to `result_logs/route_b_decode_verdict.md`, whose §3b left the
scalp-only 0.6515 flagged as **not yet established as cortical** and named these
controls as the ones that would settle it.

---

## VERDICT

**All three controls now run at full power on 14 subjects. C1 and C3 pass. C4
passes in a qualified form — and this reverses the underpowered verdict.**

The re-extraction from raw reproduces the cached baseline **bit-identically**
(0.6514916063580186, all 14 per-subject accuracies and trial counts equal to the
digit), so every cell below is directly comparable to the 0.6515 headline rather
than only to itself.

- **C1 and C3 pass.** The scalp contrast peaks in **8–13 Hz (0.6403)**, is
  **weakest in 30–45 Hz (0.5719)**, and loses only **0.0129** when a 4 Hz
  high-pass and per-trial detrend remove the low frequencies. That is a mu/alpha
  profile and the *opposite* of the `EMG` channel's signature.
- **C4: the contrast does NOT collapse under the closest achievable time
  match.** C4-near retains **0.6097** (11/14 subjects, *p* = 0.0001,
  CI [0.579, 0.642]) — **72.4%** of the baseline's above-chance effect. The
  4-subject pass reported 0.5114, below its own threshold; **that was a power
  artifact.**
- **But position in the trial is a real effect of the same aggregate size.** A
  control containing **no speech at all** — early vs late rest — reaches
  **0.6098** (13/14). Paired against the time-matched contrast subject by
  subject, the mean difference is **−0.0001** and the contrast wins in only
  6/14. On accuracy alone the two are indistinguishable.
- **The two are spectrally dissociated, and this is what decides it.** The
  dissociation the 4-subject pass rested on **holds at 14 subjects and is
  stronger**:

| cell | 1–4 Hz | 8–13 Hz | 8–13 minus 1–4 |
|---|---|---|---|
| real contrast (C4-0) | 0.5895 | **0.6403** | **+0.0508** |
| time-matched contrast (C4-near) | 0.5374 | **0.5987** | **+0.0614** |
| speech-free position null (C4-null-rest) | **0.6087** | 0.5645 | **−0.0442** |
| maximally separated (C4-far) | **0.6684** | 0.6485 | −0.0199 |

  In **8–13 Hz** the time-matched contrast beats the position null by **+0.034**;
  in **1–4 Hz** the null beats the contrast by **+0.071**. A double
  dissociation, in the direction speech physiology predicts.

**What this means for the poster.** The speech-vs-rest effect is **not** muscle,
**not** drift, and **not** wholly time-in-trial. What survives every control is
its **mu/alpha component**. A genuine position confound of comparable aggregate
magnitude also exists, it lives below 4 Hz, and it is separable from the effect
rather than identical to it. The fully time-matched figure is **0.61**, and that
is the number a reviewer should be given alongside the 0.65.

**Did the verdict change?** Yes. The 4-subject pass concluded C4 *failed* — the
contrast collapsed to chance when time-matched, and a speech-free control beat
it. At full power the collapse does not happen and the spectral dissociation
that was the only surviving argument is confirmed. §4f records the superseded
figures.

---

## 1. Baseline and scope

Every cell below is the **band-power decoder** on
`--channels scalp --rereference_subset`, LOSO, C = 0.1, the six-band filter bank
of `docs/RESCUE_PLAN_v2.md` §3.3. **`n_channels = 62`, `channels = scalp` and
`rereference_subset = true` were verified in every run JSON, all `status: OK`.**
No EEGNet cell was run — S2-SYN showed EEGNet blind to band-power effects on
these pipelines, making it the wrong instrument for a band-attribution question
and the expensive one.

| reference | acc | thr | subj ≥ thr | Wilcoxon p | 95% CI |
|---|---|---|---|---|---|
| **2b-bp, 14 subjects** (`20260802_030314`) | **0.6515** | 0.514 | 12/14 | 0.00074 | [0.612, 0.694] |

Trial counts are not uniform: MM05 and P02 have 165 trials, MM08 has 131, the
other eleven 132 — so per-subject n is 330 / 262 / 264. Each subject is judged
against a threshold computed at **its own** n; the quoted per-subject threshold
(0.553) is at the median n of 264.

Cell **C0** re-ran the baseline inside the C1/C3 driver and reproduced it
bit-identically, so every delta below is measured against a verified reference.

---

## 2. C1 — band-limited decoding (14 subjects)

Each cell uses one band's 62 log-power features and nothing else.

| cell | acc | Δ vs 0.6515 | thr | subj ≥ thr | Wilcoxon p | 95% CI | reading |
|---|---|---|---|---|---|---|---|
| C0 all six bands | 0.6515 | +0.0000 | 0.514 | 12/14 | 0.0007 | [0.612, 0.694] | reference |
| C1 1–4 Hz | 0.5895 | −0.0620 | 0.514 | 9/14 | 0.0013 | [0.551, 0.632] | drift band — **not** where the signal is |
| C1 4–8 Hz | 0.5970 | −0.0545 | 0.514 | 11/14 | 0.0005 | [0.567, 0.631] | theta |
| **C1 8–13 Hz** | **0.6403** | **−0.0112** | 0.514 | **12/14** | 0.0005 | [0.599, 0.693] | **mu/alpha — the peak** |
| C1 13–20 Hz | 0.5870 | −0.0645 | 0.514 | 11/14 | 0.0006 | [0.560, 0.614] | low beta |
| C1 20–30 Hz | 0.6034 | −0.0481 | 0.514 | 9/14 | 0.0007 | [0.566, 0.650] | high beta |
| **C1 30–45 Hz** | **0.5719** | **−0.0796** | 0.514 | **7/14** | 0.0009 | [0.540, 0.609] | **EMG band — the weakest cell** |

**The pattern is the one a genuine sensorimotor effect produces.** A single band,
8–13 Hz, retains **92.6%** of the six-band accuracy above chance (+0.1403 of
+0.1515) on 62 features instead of 372, and in the same 12 of 14 subjects. The
gamma band that would carry muscle activity is the least informative of the six
and clears the threshold in 7 of 14 subjects. The band the `EMG` channel's
artifact lives in — below 4 Hz — is second-weakest.

Every band is individually above chance, so the information is distributed
rather than confined to one band; no single band reproduces the full 0.6515.

---

## 3. C3 — drift control (14 subjects)

Per-trial linear detrend, then a 4 Hz high-pass, then re-decode. C1 removes a
band from the *features*; C3 removes it from the *signal*. They should agree.

| cell | acc | Δ vs 0.6515 | thr | subj ≥ thr | Wilcoxon p | 95% CI |
|---|---|---|---|---|---|---|
| C3, six-band features | 0.6282 | −0.0233 | 0.514 | 11/14 | 0.0001 | [0.591, 0.668] |
| **C3b, 4–45 Hz features only** | **0.6386** | **−0.0129** | 0.514 | 11/14 | 0.0005 | [0.599, 0.680] |

C3b is the cell to read: C3 keeps 62 columns that the high-pass has emptied, and
standardizing near-zero-variance features costs a little accuracy for no reason.

**Removing every frequency below 4 Hz costs 0.0129.** Slow drift and baseline
steps cannot be carrying this result.

### C1-hp — per-band attribution after drift removal

A linear trend is not periodic in the analysis window, so it leaks into *every*
band, not only the low ones. (Measured in `tests/test_route_b_c1_c4.py`: a ramp
puts 3.23 log units into 8–13 Hz against a co-present sine's own −0.69.) C1's
per-band numbers are therefore not clean attributions on their own. Repeating
them on the detrended, high-passed signal gives ones that are.

| cell | acc | Δ vs C1 same band |
|---|---|---|
| C1-hp 4–8 Hz | 0.5952 | −0.0018 |
| **C1-hp 8–13 Hz** | **0.6412** | **+0.0009** |
| C1-hp 13–20 Hz | 0.5898 | +0.0028 |
| C1-hp 20–30 Hz | 0.6011 | −0.0023 |
| C1-hp 30–45 Hz | 0.5753 | +0.0034 |

Every band moves by less than 0.004. **The 8–13 Hz peak is not low-frequency
leakage** — it survives the deletion of everything below 4 Hz intact.

---

## 4. C4 — the time-shift control (14 subjects)

### 4a. Why an exact latency match is impossible

Measured from `epoch_inds.mat`, the trial is:

```
clearing[k] ~5.0 s   REST      preceded by trial k-1's OVERT speech
<stimulus>  ~2.0 s   prompt presented
thinking[k] ~5.0 s   IMAGINED SPEECH
<overt>   1.9-13 s   spoken aloud
```

The cached extraction takes the first 4 s of each segment, so relative to the
stimulus onset the rest window spans **−5.00 to −1.00 s** and the speech window
spans **+2.03 to +6.03 s**.

The paradigm records exactly one post-stimulus period per trial and it *is* the
thinking period. **There is no rest recorded at +2 to +6 s after a stimulus**, so
no re-extraction can put the rest window at the speech window's latency. This is
a property of the acquisition design, not of the cache.

What *is* achievable: both segments are ~5 s and both windows are shorter, so
the windows slide within their own segments. Positions used, medians over all 14
subjects, relative to stimulus onset:

| variant | window |
|---|---|
| clearing onset 4 s | [−5.00, −1.00] s |
| thinking onset 4 s | [+2.03, +6.03] s |
| clearing onset 2 s | [−5.00, −3.00] s |
| clearing offset 2 s | [−2.00, **+0.00**] s — flush against the stimulus |
| thinking onset 2 s | [**+2.03**, +4.03] s — flush against the stimulus |
| thinking offset 2 s | [+5.02, +7.02] s |

The stimulus interval is taken as the **gap** between clearing and thinking,
which exists in every trial of every subject. Searching `speaking_inds` for it
instead — the first pass's method — silently loses coverage on two subjects:
MM20's `speaking_inds` holds literal duplicate entries, and MM15 has no entry in
the gap at all for 22 trials. Where a unique speaking segment *does* fall inside
the gap it agrees with it in **1837 of 1839** trials, so the definition is
validated rather than asserted.

### 4b. The rebuild is bit-faithful at full scale

The gate before any shifted cell: re-extract the **cached** window positions for
all 14 subjects and check they reproduce 0.6515.

| | acc | per-subject | n_test |
|---|---|---|---|
| cached baseline `20260802_030314` | 0.6514916063580186 | — | 3826 |
| **re-extracted `C4-0`** | **0.6514916063580186** | **identical, all 14** | **3826** |

Zero subjects differ in accuracy or in trial count, and C4-0's per-band
decomposition reproduces C1's to four decimals (0.5895 / 0.5970 / 0.6403 /
0.5870 / 0.6034 / 0.5719). The re-extraction is faithful and everything below is
interpretable.

**One defect was reproduced deliberately.** `build_route_b_cache.py` bounds each
window against the recording length but never against the segment offset, so a
segment shorter than the window is silently extended into the next trial phase.
Exactly one segment in the corpus is affected — MM09 `clearing[34]`, 3.350 s
against a 4 s window — and the anchor reproduces the overrun via an explicit
`allow_overrun` flag, refused for the offset anchor and never set for a shifted
cell. Without it the anchor would drop that trial and could not reproduce the
cache.

### 4c. The cells

Class 0 is always the rest-like member. Pooled threshold 0.514, per-subject
0.553 at the median n, n = 3826.

| cell | rest window | speech window | edge gap | acc | ≥ thr | Wilcoxon p | 95% CI |
|---|---|---|---|---|---|---|---|
| **C4-0** | clearing onset 4 s | thinking onset 4 s | 3.03 s | **0.6515** | 12/14 | 0.0007 | [0.612, 0.694] |
| C4-far | clearing onset | thinking **offset** | 8.02 s | **0.6968** | 14/14 | 0.0005 | [0.655, 0.732] |
| C4-base2s | clearing onset | thinking onset | 5.03 s | 0.6473 | 12/14 | 0.0001 | [0.605, 0.693] |
| **C4-near** | clearing **offset** | thinking onset | **2.03 s** | **0.6097** | 11/14 | 0.0001 | [0.579, 0.642] |
| C4-mid | clearing offset | thinking **offset** | 5.02 s | 0.5971 | 12/14 | 0.0005 | [0.575, 0.624] |
| **C4-null-rest** | clearing onset | *clearing offset* | 1.00 s | **0.6098** | 13/14 | 0.0005 | [0.584, 0.646] |
| C4-null-speech | thinking onset | *thinking offset* | 0.99 s | 0.5624 | 5/14 | 0.0008 | [0.537, 0.605] |

Per subject — the 14-subject spread, not just means:

| cell | MM05 | MM08 | MM09 | MM10 | MM11 | MM12 | MM14 | MM15 | MM16 | MM18 | MM19 | MM20 | MM21 | P02 | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C4-0 | 0.609 | 0.656 | 0.587 | 0.652 | 0.644 | 0.500 | 0.621 | 0.689 | 0.788 | 0.667 | 0.795 | 0.549 | 0.648 | 0.715 | 0.6515 |
| C4-far | 0.724 | 0.607 | 0.648 | 0.644 | 0.735 | 0.561 | 0.735 | 0.777 | 0.758 | 0.742 | 0.742 | 0.580 | 0.686 | 0.818 | 0.6968 |
| C4-base2s | 0.588 | 0.664 | 0.591 | 0.655 | 0.674 | 0.504 | 0.572 | 0.712 | 0.773 | 0.644 | 0.792 | 0.538 | 0.610 | 0.745 | 0.6473 |
| **C4-near** | 0.582 | 0.546 | 0.617 | 0.568 | 0.614 | 0.519 | 0.602 | 0.674 | 0.689 | 0.682 | 0.697 | 0.527 | 0.652 | 0.567 | **0.6097** |
| C4-mid | 0.636 | 0.622 | 0.572 | 0.598 | 0.686 | 0.527 | 0.580 | 0.580 | 0.689 | 0.591 | 0.614 | 0.572 | 0.557 | 0.536 | 0.5971 |
| **C4-null-rest** | 0.606 | 0.569 | 0.568 | 0.564 | 0.591 | 0.576 | 0.621 | 0.731 | 0.636 | 0.617 | 0.731 | 0.576 | 0.523 | 0.627 | **0.6098** |
| C4-null-speech | 0.588 | 0.542 | 0.640 | 0.545 | 0.515 | 0.489 | 0.527 | 0.515 | 0.553 | 0.633 | 0.542 | 0.549 | 0.727 | 0.509 | 0.5624 |

MM12 remains the weakest subject throughout — 0.500 on the anchor, the same
single-class collapse the channel audit recorded. Its entire cached result was
the `EMG` channel.

### 4d. The three analyses, at full power

**(i) The closest achievable latency match — it survives.** C4-near puts the
rest window flush against the stimulus onset and the speech window flush against
the stimulus offset, both 0 s from the same event marker, the minimum separation
the paradigm permits. It scores **0.6097**, well above its 0.514 pooled
threshold, in **11 of 14** subjects, *p* = 0.0001 — retaining **72.4%** of the
baseline's above-chance effect. The 4-subject pass had this at 0.5114, *below*
threshold, and concluded the contrast collapsed. It does not.

*What remains unmatched:* one window precedes the stimulus and the other follows
it, so the speech window still contains any stimulus-evoked response and
post-stimulus alpha rebound. No re-extraction can remove that.

**(ii) The speech-free control — position is real.** C4-null-rest discriminates
early clearing from late clearing; **both windows are rest**, no imagined speech
anywhere. It reaches **0.6098** in 13/14 subjects. Paired against C4-near
subject by subject the mean difference is **−0.0001**, and the contrast exceeds
the null in only **6 of 14**. On aggregate accuracy the two are
indistinguishable. Position in the trial is not a small effect.

**(iii) The position gradient.** The 2 × 2 over window placement (2 s windows,
so all four cells are directly comparable):

| | speech at thinking onset | speech at thinking offset | effect of a later speech window |
|---|---|---|---|
| rest at clearing onset | 0.6473 | 0.6968 | **+0.0495** |
| rest at clearing offset | 0.6097 | 0.5971 | **−0.0126** |
| effect of a later rest window | **−0.0376** | **−0.0997** | |

Accuracy is **not** a function of the gap alone — the two 5 s-gap cells differ by
0.050. At full power the **rest** window's position is the larger and more
consistent factor, and it runs one way: moving the rest window later, away from
the previous trial's overt speech and toward settled rest, costs 0.038–0.100.
(The 4-subject pass reported the opposite emphasis — speech position dominant at
+0.08 to +0.12, rest position negligible at −0.00 to −0.04. That ordering did
not survive the added subjects.)

The natural reading: part of the cached contrast comes from the **rest** class
being contaminated by recovery from the preceding overt speech, not from the
speech class containing imagined speech.

### 4e. The spectral dissociation — the decisive analysis

| cell | 1–4 | 4–8 | 8–13 | 13–20 | 20–30 | 30–45 | all six |
|---|---|---|---|---|---|---|---|
| C4-0 real contrast | 0.5895 | 0.5970 | **0.6403** | 0.5870 | 0.6034 | 0.5719 | 0.6515 |
| **C4-near time-matched** | 0.5374 | 0.5585 | **0.5987** | 0.5372 | 0.5484 | 0.5212 | 0.6097 |
| **C4-null-rest speech-free** | **0.6087** | 0.5598 | 0.5645 | 0.5559 | 0.5565 | 0.5717 | 0.6098 |
| C4-far max separation | **0.6684** | 0.6419 | 0.6485 | 0.6415 | 0.6249 | 0.6370 | 0.6968 |

**The dissociation holds at 14 subjects, and is larger than it was at 4.**

- Every cell containing **speech** peaks in **8–13 Hz**: C4-0 at 0.6403
  (12/14), C4-near at 0.5987 (8/14).
- Every cell driven by **position** peaks in **1–4 Hz**: C4-null-rest at 0.6087
  (10/14), C4-far at 0.6684 (12/14).
- Head to head: in **8–13 Hz** the time-matched contrast beats the speech-free
  null **0.5987 vs 0.5645**; in **1–4 Hz** the null beats the contrast
  **0.6087 vs 0.5374**. A double dissociation.
- Time-matching *sharpens* the profile rather than flattening it: C4-near's
  8-13-minus-1-4 margin is **+0.0614**, larger than the untouched contrast's
  **+0.0508**. Removing the position confound removes low-frequency accuracy and
  leaves mu/alpha nearly intact.

This is the finding that was worth checking at full power, and it survived. It
is also consistent with C3 from the other direction: deleting everything below
4 Hz at the signal level cost the 14-subject contrast only 0.0129.

**The caveat on the null still stands, and the band profile supports it.**
C4-null-rest is not a *pure* position control: early clearing directly follows
the previous trial's overt speaking, so that window carries post-movement
recovery. Its profile — a 1–4 Hz peak (0.6087) with 30–45 Hz second (0.5717) —
is the signature of slow recovery plus residual articulator activity, not of
abstract "position". Read carefully, it says the **rest class as cached is
contaminated by the end of overt speech**.

### 4f. Superseded: the 4-subject figures

Retained, not deleted. The first C4 pass ran on MM12, MM14, MM16 and MM21 — the
only subjects whose raw recordings were materialized at the time. With 4
subjects LOSO trains on 3, which cost 0.0843 of anchor accuracy (0.5672 against
0.6515), and a one-sided Wilcoxon could not fall below p = 0.0625.

| cell | 4 subjects (superseded) | 14 subjects | change |
|---|---|---|---|
| C4-0 anchor | 0.5672 | **0.6515** | +0.0843 |
| C4-near | **0.5114** *(below threshold)* | **0.6097** *(11/14)* | **+0.0983** |
| C4-null-rest | 0.5748 | 0.6098 | +0.0350 |
| C4-far | 0.6297 | 0.6968 | +0.0671 |
| C4-mid | 0.5909 | 0.5971 | +0.0062 |
| C4-base2s | 0.5133 | 0.6473 | +0.1340 |
| C4-null-speech | 0.5275 | 0.5624 | +0.0349 |
| C4-cached4 (4-subject anchor check) | 0.5672 | — | not re-run |

**Two conclusions from that pass did not survive.** (1) "The contrast collapses
to chance when time-matched" — C4-near rose by 0.098 and now clears its
threshold in 11/14. (2) "The speech-free null matches or beats the real contrast
in 2 of 4 subjects, so position buys as much as speech state" — the null still
matches on aggregate accuracy, but the added subjects made the spectral
separation between them decisive rather than suggestive.

**One conclusion strengthened:** the 1–4 Hz vs 8–13 Hz dissociation between the
position null and the real contrast, which at 4 subjects was the only argument
keeping the result alive, is larger at 14.

The superseded run_ids remain in `result_logs/runs/` and are listed by
`scripts/make_route_b_c1_c4_report.py`, which always takes the newest run per
`config.control_cell`.

---

## 5. How C1, C3 and C4 fit together

| question | control | answer |
|---|---|---|
| Is the scalp result myogenic? | C1 | **No.** 30–45 Hz is the weakest of six bands, 7/14 subjects. |
| Is it slow drift or a baseline step? | C1, C3 | **No.** 1–4 Hz is second-weakest; deleting everything below 4 Hz costs 0.0129. |
| Is it sensorimotor? | C1, C1-hp | **Consistent with it.** 8–13 Hz is the peak and survives drift removal unchanged. |
| Does it survive the closest achievable time match? | C4-near | **Yes.** 0.6097, 11/14, *p* = 0.0001 — 72.4% of the above-chance effect. |
| Is there a real time-in-trial effect? | C4-null-rest | **Yes.** 0.6098, 13/14, from two *rest* windows with no speech in the cell. |
| Are the two the same effect? | C4 band decomposition | **No.** The contrast is 8–13 Hz-dominant (+0.061 over 1–4 Hz once time-matched); the position null is 1–4 Hz-dominant (−0.044). |

**The synthesis.** Two effects are present in these recordings and they are
separable. A **mu/alpha** effect that tracks speech state, survives time
matching, survives drift removal, and is weakest in the muscle band. And a
**sub-4 Hz** effect that tracks position in the trial, is largest when the two
windows are furthest apart, and appears in full strength between two rest
windows containing no speech at all. The cached 0.6515 contains both. The
mu/alpha part is the finding; the low-frequency part is a confound.

**What is still not established.** C4-near is the closest match the paradigm
allows, not a perfect one: its speech window still follows the stimulus while
its rest window precedes it, so stimulus-evoked response and post-stimulus alpha
rebound remain inside it. Since the surviving effect is mu/alpha, **alpha
rebound is the specific alternative that C4 cannot exclude** — a window 2 s
after a prompt is exactly where it would sit. Separating covert articulation
from post-stimulus alpha needs the time-resolved analysis in S10 (sliding
window with cluster correction, and the temporal generalization matrix), not
another window shift.

---

## 6. What to report

Safe to use today:

> Speech-attempt vs rest decoded across unseen subjects (LOSO) at **0.65**
> (95% CI [0.61, 0.69], 12/14 subjects above their binomial significance
> threshold, Wilcoxon *p* = 0.0007) from the 62 scalp EEG channels,
> re-referenced to the scalp mean. Band-limited controls place the effect in
> **8–13 Hz** (0.640) and show it weakest in 30–45 Hz (0.572), and it loses only
> 0.013 under a 4 Hz high-pass with per-trial detrending, so it is explained by
> neither muscle activity nor slow drift. Re-extracting both windows from the
> continuous recording so that each sits flush against the prompt — the closest
> temporal match the paradigm permits — retains **0.61** (11/14 subjects,
> *p* = 0.0001). A speech-free control contrasting two *rest* windows at
> different positions in the trial does decode, at 0.61, so position in the
> trial is a real effect; but it is spectrally distinct from the speech
> contrast, peaking below 4 Hz (0.609) where the time-matched speech contrast
> peaks at 8–13 Hz (0.599). In the mu/alpha band the speech contrast exceeds the
> position control; below 4 Hz the ordering reverses.

Shorter, for a slide:

> **0.65** LOSO speech-vs-rest from 62 scalp channels; **0.61** with both
> windows time-matched to the prompt. The effect is mu/alpha (8–13 Hz) and is
> dissociated from a co-present sub-4 Hz time-in-trial confound.

Do **not** write, in any form:

- "EEG-based speech-state decoding at 0.88–0.96" (superseded by the channel audit)
- "the artifact controls all passed" without stating that a real time-in-trial
  effect of comparable aggregate size exists and that the two were separated
  spectrally, not by accuracy
- the 4-subject C4 figures from the first pass (§4f), in particular the 0.5114
  "collapses to chance" result, which does not replicate
- any claim that the surviving effect is specifically covert articulation rather
  than post-stimulus alpha rebound — C4 cannot separate those (§5)

---

## 7. Provenance

Caches: `karaone_speech-vs-rest_4.0s_128.0hz_1.0-45.0`, sha256
`a1a8635b7f981fd4…`, unmodified; and
`karaone_route_b_timeshift_128.0hz_1.0-45.0`, rebuilt 2026-08-02 by
`scripts/build_route_b_timeshift_cache.py` with the `build_route_b_cache.py`
preprocessing chain verbatim (60 Hz notch, 1–45 Hz, `pick_types(eeg)`, CAR over
68, resample 128 Hz), **14 subjects, 1913 trials per class, 3826 rows per cell —
matching the source cache exactly**.

Splits from `src/eval/protocols.py` with `assert_split_valid` before every fit.
Statistics from `src/eval/stats.py` (exact binomial, BCa bootstrap, 10,000
resamples), each subject judged at its own fold n. Git SHA `9e1d35c`.

Drivers: `scripts/route_b_c1_c3.py`, `scripts/route_b_c4.py`,
`scripts/build_route_b_timeshift_cache.py`. Collector:
`scripts/make_route_b_c1_c4_report.py` → `result_logs/route_b_c1_c4_cells.json`.
Assertions: `tests/test_route_b_c1_c4.py` (13 tests), written before the
controls; the three added for this pass pin the `allow_overrun` behaviour that
lets the anchor reproduce the cache's segment-overrun defect.

| cell | run_id |
|---|---|
| C0 | `20260802_055540_bandpower_lr_karaone_route_b_LOSO` |
| C1 1–4 / 4–8 / 8–13 Hz | `20260802_055541…` (`__2`, `__3`) |
| C1 13–20 / 20–30 / 30–45 Hz | `20260802_055542…` (`__2`, `__3`) |
| C3 | `20260802_055610_bandpower_lr_karaone_route_b_LOSO` |
| C3b | `20260802_055611_bandpower_lr_karaone_route_b_LOSO` |
| C1-hp 4–8 Hz | `20260802_055611…__2` |
| C1-hp 8–13 / 13–20 / 20–30 / 30–45 Hz | `20260802_055612…` (`__2`, `__3`, `__4`) |
| **C4-0** (14 subj) | `20260802_105117_bandpower_lr_karaone_route_b_LOSO` |
| C4-0 anchor gate (14 subj, standalone) | `20260802_105029_bandpower_lr_karaone_route_b_LOSO` |
| C4-base2s | `20260802_105132_bandpower_lr_karaone_route_b_LOSO` |
| C4-far | `20260802_105139_bandpower_lr_karaone_route_b_LOSO` |
| C4-mid | `20260802_105148_bandpower_lr_karaone_route_b_LOSO` |
| **C4-near** | `20260802_105156_bandpower_lr_karaone_route_b_LOSO` |
| **C4-null-rest** | `20260802_105208_bandpower_lr_karaone_route_b_LOSO` |
| C4-null-speech | `20260802_105217_bandpower_lr_karaone_route_b_LOSO` |

Per-band C4 cells carry `__2`–`__3` suffixes on their parent's timestamp; all
are resolvable through `config.control_cell`, which is an exact key. The
collector matches on that field rather than on notes substrings — the verdict
document records why (`"cell 3"` is a prefix of `"cell 3b"`, which once reported
a one-channel result as a six-channel one).

**Superseded runs.** 52 older runs across 39 cells remain in
`result_logs/runs/` (append-only). Three causes, none affecting a reported
number: the C1/C3 sweep was re-run after a hand-typed comparator constant
(`0.6515183920…` for the logged `0.6514916063…`) made the C0 exactness check
report MISMATCH on a bit-identical reproduction; C4's first attempt was re-run
after `assert_split_valid` correctly rejected it, the two members of a null cell
having collided on `uid` because `TrialIndex.uid` does not include `window`; and
the entire 4-subject C4 pass was superseded by this 14-subject one (§4f). The
collector always takes the newest run per cell.
