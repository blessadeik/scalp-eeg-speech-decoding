# Route B channel audit — is the 0.881 result decoding a non-cortical channel?

**2026-07-31. Read-only. No decoder was run. No cache was modified.**

---

## VERDICT

**NEITHER — the `EMG` channel is a continuously-sampled analog channel (not a discrete
marker), but its class-discriminative content is a sub-4 Hz baseline step, not muscle
activity; so it is neither a trigger line nor credible facial EMG, and the 0.881 result
is not yet safe.**

The channel is not a trigger: it takes 32,041 distinct values and changes on 99.92% of
consecutive samples, where the actual `Trigger` channel is constant. But it is not
plausible facial EMG either: its thinking-vs-clearing power ratio is 12.3× below 4 Hz and
only 1.11–1.20× across 13–50 Hz, which is the band where surface EMG is strongest. The
discriminative content is a low-frequency baseline shift on a channel carrying a ~20 mV DC
offset, roughly a thousand times scalp-EEG amplitude.

For the manuscript this matters because **neither of the two prepared sentences is
available.** It cannot be called peripheral muscle physiology, and it cannot be dismissed
in one line as a trigger artifact. What is established is narrower and still serious: a
single non-cortical channel separates the two Route B classes at Cohen's *d* = 10.5 in the
cache, against 0.379 for the best scalp channel, and the cache's common average reference
spread that signal into all 62 scalp channels. **Whether the 0.881 survives is decided by
the two decode runs, which are deferred to tomorrow at your instruction.** Until they run,
the number should not go in a submission.

---

## 1. The 68 channels

Cache: `karaone_speech-vs-rest_4.0s_128.0hz_1.0-45.0`.

The caches store `X`, `y` and `session` but **no channel names** — a provenance gap that is
why this channel sat unexamined. The order below was recovered by replaying the exact pick
used by the builder, `mne.pick_types(raw.info, eeg=True, stim=False, misc=False,
eog=False)`, against all seven locally available `.cnt` files (MM12, MM14, MM15, MM16,
MM18, MM20, MM21). **All seven produced an identical 68-name order**, and the same order
appears in the BIDS export, which additionally carries `Trigger` (dropped by the pick).

### The 62 scalp EEG channels (cache indices 0–63, excluding 32 and 42)

```
FP1  FPZ  FP2  AF3  AF4  F7   F5   F3   F1   FZ   F2   F4   F6   F8
FT7  FC5  FC3  FC1  FCZ  FC2  FC4  FC6  FT8  T7   C5   C3   C1   CZ
C2   C4   C6   T8   TP7  CP5  CP3  CP1  CPZ  CP2  CP4  CP6  TP8  P7
P5   P3   P1   PZ   P2   P4   P6   P8   PO7  PO5  PO3  POZ  PO4  PO6
PO8  CB1  O1   OZ   O2   CB2
```

### The 6 extras — none is cortical

| idx | channel | what it is | scalp EEG? |
|---|---|---|---|
| 32 | `M1` | left mastoid — a reference site, not a recording site | no |
| 42 | `M2` | right mastoid — same | no |
| 64 | `VEO` | vertical electro-oculogram — eye movement / blink | no |
| 65 | `HEO` | horizontal electro-oculogram — lateral eye movement | no |
| 66 | `EKG` | electrocardiogram — cardiac | no |
| 67 | `EMG` | labelled electromyogram — see §3 | no |

`M1`/`M2` sit on the head but are reference electrodes, so they are excluded from "scalp
EEG" in the sense the manuscript uses the term. That gives exactly 62 + 6 = 68 and
reconciles the cache with KaraOne's documented 62-channel count.

They are all in the cache because `mne.pick_types(eeg=True)` selects on the *file's*
declared channel type, and the `.cnt` header types every channel — including `Trigger` — as
`eeg`. That is a property of the file, not of the electrode.

---

## 2. Between-class separation, every non-scalp channel

Separation is |mean(thinking) − mean(clearing)| in units of the across-trial SD, i.e.
Cohen's *d*. Route B's classes are exactly these two segments (`rest = clearing_inds`,
`speech = thinking_inds`).

### 2a. Raw `.cnt`, before any preprocessing — per-trial mean amplitude

Median over MM12, MM14, MM16, MM21:

| channel | *d* (SD) |
|---|---|
| `M1` | 0.04 |
| `M2` | 0.04 |
| `VEO` | 0.04 |
| `HEO` | 0.05 |
| `EKG` | 0.07 |
| **`EMG`** | **68.47** |
| 62 scalp channels (median) | 0.04 |

Per subject `EMG` scores 80.77, 63.07, 49.27, 73.86. **Five of the six extras are
indistinguishable from scalp channels. The sixth is not — it is three orders of magnitude
away from everything else in the recording.**

### 2b. In the cache — what the model actually sees

After the 1–45 Hz filter, 68-channel CAR and resampling to 128 Hz. Median over all 14
subjects. Two statistics, because the pipeline's high-pass removes one and not the other:

| channel | *d* (per-trial mean amplitude) | *d* (per-trial log power) |
|---|---|---|
| `M1` | 2.113 | 0.111 |
| `M2` | 0.222 | 0.121 |
| `VEO` | 1.229 | 0.270 |
| `HEO` | 0.409 | 0.902 |
| `EKG` | 0.449 | 0.680 |
| **`EMG`** | **9.035** | **10.476** |
| 62 scalp (median) | 2.826 | 0.186 |
| 62 scalp (max) | — | 0.379 (`FP1`) |

**`EMG` retains *d* = 10.5 on log power inside the cache.** A single feature at *d* = 10.5
is near-perfect separation — a classifier with access to this channel alone does not need
any other.

### 2c. The CAR contamination — why channel selection alone is not enough

The scalp median of *d* = 2.826 on mean amplitude should not be possible after a 1 Hz
high-pass. It is not cortical signal. The cache CAR was computed over all 68 channels, and
a CAR subtracts the channel mean, so any signal on any channel is spread into every other
at −1/68 of its amplitude. Verified directly:

- **62 of 62** scalp channels carry the class difference with the sign *opposite* to `EMG`.
- Observed scalp class-difference −2.645e-6 V vs −Δ(`EMG`)/67 = −2.527e-6 V predicted —
  agreement within 5%.
- Re-referencing the 62 scalp channels to their own mean drops their *d* from 3.658 to
  **0.138**, an essentially exact removal.

The algebra is exact: `stored_i − mean_S(stored) = orig_i − mean_S(orig)`, so the 68-channel
mean cancels. **Consequence: dropping the six columns does not remove their influence — it
is already baked into the stored values of the kept ones. A scalp-only decode must also
re-reference to the scalp mean, or it still contains the contamination.** This is why
tomorrow's run needs both variants; see §5.

---

## 3. Is `EMG` a recording or a marker channel? Three checks

### 3a. `.cnt` header type and units

Uninformative. The Neuroscan header types **every** channel as `eeg`, including `Trigger`.
Units are volts throughout. The header cannot distinguish them.

### 3b. BIDS `channels.tsv` `type` field

Also uninformative, and for a worse reason — it was written blindly by our conversion:

| name | type | units | description | status |
|---|---|---|---|---|
| FP1 | EEG | V | ElectroEncephaloGram | good |
| CZ | EEG | V | ElectroEncephaloGram | good |
| M1, M2, VEO, HEO, EKG, **EMG** | EEG | V | ElectroEncephaloGram | good |
| Trigger | EEG | V | ElectroEncephaloGram | **bad** |

Every channel is declared an EEG channel measuring ElectroEncephaloGram, including the
trigger line. The only channel carrying any distinguishing metadata is `Trigger`, marked
`bad`. **Neither file format tells us what these electrodes were.**

### 3c. Value distribution — the check that does discriminate

Whole recording, sub-MM12, 2,090,900 samples at 1000 Hz:

| channel | distinct values | % of samples | unchanged sample-to-sample | range (V) |
|---|---|---|---|---|
| `Trigger` | **1** | 0.00% | **100.00%** | +6.554e-2 (constant) |
| `EMG` | 32,041 | 1.53% | 0.08% | +1.703e-2 … +2.639e-2 |
| `EKG` | 76,369 | 3.65% | 0.27% | −2.961e-2 … +3.178e-2 |
| `VEO` | 18,521 | 0.89% | 0.66% | −1.715e-3 … +2.410e-3 |
| `FP1` | 762,201 | 36.45% | 0.02% | −1.124e-2 … −7.856e-3 |
| `CZ` | 1,347,724 | 64.46% | 0.07% | −1.114e-2 … −5.112e-3 |

**`EMG` is continuous, not near-discrete.** It changes on 99.92% of consecutive samples and
takes tens of thousands of levels. A marker channel looks like `Trigger`: one value, never
changing. So the "it is a trigger line" hypothesis is **rejected**.

Two things are still abnormal. Its range is **entirely positive** with a ~20 mV DC offset —
about 1000× scalp-EEG amplitude — and its distinct-value count (1.53%) is an order of
magnitude below `FP1` (36%) and `CZ` (64%), i.e. far more quantized than a scalp channel at
the same gain.

### 3d. Is it *facial EMG*? The spectral test says no

Genuine surface EMG is broadband and dominated by roughly 20–150 Hz. Thinking/clearing
power ratio on the `EMG` channel, raw `.cnt`, median over MM12/MM14/MM16/MM21:

| band | ratio |
|---|---|
| 1–4 Hz | **12.31×** |
| 4–8 Hz | 2.05× |
| 8–13 Hz | 1.40× |
| 13–30 Hz | **1.20×** |
| 30–50 Hz | **1.11×** |

At finer resolution (Welch, nperseg 2048), the apparent high-frequency elevation is mostly
line noise, not muscle:

| measure | ratio |
|---|---|
| 60 Hz harmonics (60…420 Hz) | 2.03× |
| off-harmonic 50–450 Hz | 1.29× |
| same measures on `EKG` | 1.01× / 0.94× |
| same measures on `CZ` | 0.96× / 0.96× |

**The elevation is overwhelmingly sub-4 Hz, and 13–50 Hz — where surface EMG is
strongest — is the flattest part of the spectrum.** That is the signature of a baseline
step, not of muscle recruitment. `EKG` and `CZ` show no such effect, so it is specific to
this channel rather than a global state change.

**Conclusion for §3.** Continuously sampled, so not a trigger. Not myographic in spectral
character, so not credible facial EMG. Most consistent with a DC-coupled channel whose
baseline shifts with task state — a saturated, poorly-referenced or polarizing electrode.
The mechanism is not established here and the honest description is *a non-cortical channel
carrying a state-locked low-frequency baseline shift of unknown origin*.

---

## 4. Verdict

**NEITHER.**

- Not **LEAK** in the literal sense the option describes: it is not a marker/trigger
  channel. The discreteness test rejects that cleanly (§3c).
- Not **PERIPHERAL**: it is not genuine facial EMG. The spectral test rejects that (§3d).
  Describing it as peripheral muscle activity in the manuscript would be a claim the data
  do not support.

What it is instead: a continuously-recorded, non-cortical channel whose class-discriminative
content is a sub-4 Hz baseline step, at *d* = 10.5 in the cache versus 0.379 for the best
scalp channel — and whose signal the 68-channel CAR distributed into all 62 scalp channels
before they were stored.

**This does not by itself void 0.881, and it does not rescue it.** The channel is
near-perfectly class-separable and is in the training data, so the classifier *could* have
used it; whether it *did*, and whether the scalp channels carry anything once the
contamination is removed, is exactly what the two decode runs measure. That is the
difference between "the headline is void" and "the headline survives its most likely
artifact explanation" — and it cannot be settled by inspection.

Note the asymmetry in what the runs can show. If scalp-only-with-re-reference holds near
0.88, the result stands and is *better defended* than before. If it collapses while
non-scalp-only reaches 0.88, the headline is void. Both outcomes are worth having before a
submission; neither is available tonight.

---

## 5. What to run tomorrow — four cells, not two

All LOSO, EEGNet, every other setting identical to run
`20260728_115049_eegnet_karaone_LOSO` (epochs 100, patience 8, batch 32, lr 1e-3, wd 1e-4,
dropout 0.3, F1 8, D 2, kern_length 64, val_frac 0.2). Baseline for comparison, recomputed
tonight from that run's folds: **0.8808**, SD 0.138, n_test 3826, threshold 0.514,
**14/14** subjects at or above it, Wilcoxon p = 0.00048, 95% CI [0.796, 0.943].

| cell | channels | flags | what it decides |
|---|---|---|---|
| 2a | scalp, as stored | `--channels scalp` | what a naive channel selection gives — **still contaminated** (§2c) |
| **2b** | scalp, re-referenced | `--channels scalp --rereference_subset` | **the real scalp-only test** |
| **3** | the 6 non-scalp | `--channels nonscalp` | whether the extras alone carry the result |
| 3b | `EMG` alone | `--channels emg` | attributes it to one channel or spreads it over six |

Cells **2b** and **3** are the verdict; 2a and 3b are attribution. Running only "scalp-only"
and "non-scalp-only" without the re-reference would produce a scalp-only number that still
contains the contamination and could read as falsely reassuring — the single most important
consequence of §2c.

The plumbing is in place and tested (`src/preprocessing/channels.py`,
`tests/test_channels.py`, 11 tests passing; `--channels` / `--rereference_subset` added to
`scripts/train.py`, defaulting to a byte-exact no-op so no logged run changes meaning).
Expect roughly 30–60 minutes per cell at 14 folds.

**Also worth checking, and cheap:** the same six channels are in
`karaone_imagined_all` and `karaone_spoken_all` (both 68-channel, both CAR'd the same way).
For a *prompt* contrast a state-locked channel is not label-informative, so S6's
phonological battery is not threatened the way Route B is. But the 20 mV DC offset is large
enough to distort per-channel normalization and any spatial filter, so `--channels scalp
--rereference_subset` is probably the right default there too.

---

## 6. Provenance

- Channel order: replayed builder pick against 7 `.cnt` files, identical in all 7.
- Separation §2a, §3d: `data/raw/karaone/{MM12,MM14,MM16,MM21}`, raw `.cnt`, segment bounds
  from `epoch_inds.mat`.
- Separation §2b, CAR check §2c: the cache itself, all 14 subjects,
  sha256 `a1a8635b7f981fd4…`.
- Value distribution §3c: sub-MM12 raw `.cnt`, whole recording.
- Baseline statistics §5: `result_logs/runs/20260728_115049_eegnet_karaone_LOSO.json`,
  recomputed with `src/eval/stats.py` (exact binomial threshold, BCa bootstrap CI).
- Segment structure and the `EMG` channel's first appearance:
  `result_logs/karaone_segment_diagnostic.md`.
- No decoder was run. No cache was modified. Nothing was committed.
