# S18-SPATIAL — is the 62–100 Hz information peripheral or central?

**VERDICT: AMBIGUOUS, leaning muscular.** The pre-registered weight-map test failed
its own consistency gate. A second, more robust instrument gives directional support
for the muscular account but does not settle it. **The muscular verdict of S18 still
rests principally on the frequency profile, not on location.**

---

## Why this was run

S18 found imagined-phrase decoding on BCIC2020-3 rising monotonically with frequency
and peaking at 62–100 Hz — the myogenic spectral signature (Muthukumaraswamy 2013,
*Front Hum Neurosci* 7:138: muscle bandwidth ~20–300 Hz overlaps entirely with
high-frequency neural activity). That verdict rested on **frequency alone**, and
`s18_bcic2020_validation.md` §4 named the gap: this corpus has 64 scalp electrodes and
no EOG/EMG/EKG, so the artifact-channel decoder that settled S2 C8 cannot be run.

Location is the discriminator frequency cannot supply:

- **muscle** → mass over the temporal chain (T7/T8, FT7–10, TP7–10, F7/F8), sitting over
  temporalis, masseter and neck;
- **high-gamma speech coding** → mass over the central strip (FC/C/CP), over speech-motor
  cortex. Real in intracranial ECoG, much harder on scalp EEG, but the live alternative.

## Test 1 — decoder weight maps. FAILED ITS GATE.

The band-power `LogisticRegression` coefficients map 1:1 onto channels × bands and had
been discarded in every fold of every run since S0. `src/eval/spatial_weights.py` keeps
them; per-channel importance is mean |coef| over classes and bands, comparable across
channels because a `StandardScaler` precedes the LR.

**The gate, fixed before running:** a per-channel map that differs between people is
noise however clean its centre of mass looks, so mean pairwise correlation across the 15
per-subject maps must reach 0.30 before any location is interpreted.

| band | map consistency | verdict |
|---|---|---|
| 8–30 Hz | **+0.118** | below floor |
| 30–45 Hz | **+0.078** | below floor |
| 62–100 Hz | **+0.104** | below floor |

All three fail, by a wide margin. **No location may be read from these maps**, and the
pre-registered verdict is therefore AMBIGUOUS regardless of what the centres of mass say.

For the record, and not to be interpreted as a location claim: weighted mean theta was
73.62° at 8–30 Hz against 74.42° at 62–100 Hz (p = 0.169, n.s.), temporal-chain mass was
flat (p = 0.561), and central-strip mass **fell** from 32.3% to 28.6% (p = 0.0015).

**The consistency failure is itself informative.** Spatial patterns that do not agree
between people are what you would expect both from individual musculature and cap
placement *and* from the project's central finding that nothing transfers across
subjects. It is not evidence for either account, but it is consistent with both.

## Test 2 — ROI ablation. Directional support, not confirmation.

Run because Test 1 failed, using the project's established spatial instrument: re-run the
decoder on one region only and compare accuracies, as C8b and S17-V2 did. This needs no
assumption that a coefficient is interpretable.

**The capacity caveat is handled.** The central strip has 20 channels and the temporal
chain 12, and accuracy rises with channel count independently of anatomy. Each contrast
runs twice — at full size (central *advantaged*) and with central subsampled to 12 by even
spacing.

| band | central (20 ch) | central matched (12 ch) | temporal (12 ch) |
|---|---|---|---|
| 8–30 Hz | 0.2643 | 0.2607 | 0.2617 |
| 30–45 Hz | 0.2973 | 0.2827 | **0.3030** |
| 62–100 Hz | 0.2947 | 0.2832 | **0.3073** |

At 62–100 Hz, **12 temporal channels beat 20 central ones** (0.3073 vs 0.2947) despite the
capacity disadvantage — the *a fortiori* case.

**The test that matters is the interaction**, not the per-band p-values: the muscular
account predicts the temporal advantage should *grow* with frequency, and that is a single
question with a single test.

| | 8–30 Hz | 62–100 Hz | growth | subjects | Wilcoxon p |
|---|---|---|---|---|---|
| temporal − central (matched, 12 v 12) | +0.0010 | +0.0242 | **+0.0232** | 11/15 | **0.0248** |
| temporal − central (full, 12 v 20) | −0.0027 | +0.0127 | +0.0153 | 8/15 | 0.147 |

So the channel-matched interaction is significant at p = 0.025 and the unmatched one is
not.

**Two reasons not to over-read this.** Six per-band contrasts were run, and Bonferroni
across them would require p < 0.0083 — the interaction does not clear that, though it is a
single pre-specified question rather than one of six. And the effect is small in absolute
terms: 2.3 accuracy points on a task whose overall spread is ~0.26–0.38.

## What this does to the S18 verdict

**It does not change it, and it does not confirm it.** The muscular reading of
BCIC2020-3 continues to rest principally on the **frequency profile** — monotone across
eight bands, peak at 62–100 Hz, 15/15 subjects, and 30–45 Hz alone beating the full
six-band filterbank. That evidence is strong and is unaffected by anything here.

The spatial evidence adds a consistent but weak second strand: the temporal chain becomes
relatively more informative as frequency rises, significantly so when channel count is
matched. It is directional support, not a measurement of muscle.

**What would settle it** is an EMG channel to correlate against, which this corpus does
not have. The [Zenodo directional-words corpus](https://www.nature.com/articles/s41597-026-07809-9)
— 22 subjects, overt *and* covert articulation of six direction words, **with masseter and
laryngeal EMG recorded** — is the instrument for that, and remains the highest-value next
dataset.

## Recommended framing

Lead with the muscular finding as **the strongest available hypothesis**, carried by the
frequency evidence, with the spatial result reported as supporting-but-weak and the EMG
test named as the outstanding work. Do not present it as established. That is defensible
under questioning in a way an unqualified claim would not be.

## Provenance

`scripts/bcic2020_spatial.py` → `result_logs/bcic2020_spatial.json`.
Cache `bcic2020_imagined5_256.0hz_1.0-100.0`, seed 42, `OMP_NUM_THREADS=4`.
Channel registry and ROIs: `src/preprocessing/bcic2020_channels.py`
(64 names frozen and asserted against every `channels.tsv` and the EDF header).
Weight extraction: `src/eval/spatial_weights.py`.

These are **backward-model** weights; Haufe et al. (2014) *NeuroImage* 87:96–110 caution
that discriminative weights are not directly source-interpretable — a large weight can
mark a channel used to cancel noise. The framing here is comparative (same decoder, same
subjects, same trials, only the band changes), which weakens but does not remove that
objection. The ROI ablation is not subject to it at all, which is part of why it is the
instrument the conclusion leans on.