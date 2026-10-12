# KaraOne trial-segment diagnostic — 2026-07-31

Read-only diagnostic run while building the S0-format caches. Reproduce with:

```
python scripts/karaone_segment_diagnostic.py
```

Covers the 7 of 14 subjects whose raw `.cnt` / `epoch_inds.mat` are still on local
disk (MM05, MM12, MM14, MM16, MM19, MM21, P02). The other 7 raw subject directories
were emptied at some point before or during the S0-PRE-C relocation and now contain
only `.DS_Store` — the BIDS export under `data/bids/karaone/` is intact for all 14
and remains the source of truth for cache builds.

---

## 1. The trial structure

Each trial is four consecutive segments, in this order:

| segment | `epoch_inds.mat` key | median duration | within-subject spread (max − min) |
|---|---|---|---|
| clearing (rest) | `clearing_inds[i]` | 4.99 s | 0.042 s |
| **pre-thinking** | `speaking_inds[2i]` | **2.00 s** | **0.073 s** |
| thinking (imagined) | `thinking_inds[i]` | 5.00 s | 0.037 s |
| **post-thinking** | `speaking_inds[2i+1]` | **2.3 s** | **9.995 s** |

Total cadence ≈ 14.6 s. Segments do not overlap; the gap between the pre-thinking
segment and thinking is 17–61 ms.

## 2. Q1 — what our BIDS export calls "spoken" is probably the stimulus, not speech

`src/dataio/karaone_to_bids.py` exports `speaking_inds[2i]` — the **pre-thinking**
entry — as the `spoken/<prompt>` event (codes 101–111). Every KaraOne cache with a
`spoken` condition therefore describes the pre-thinking segment.

The duration spread above argues that this segment is **not** self-paced overt
production:

- The pre-thinking segment is rigidly 2.00 s (spread 0.073 s across a subject's
  ~132 trials). A scripted stimulus presentation is fixed-length.
- The post-thinking segment ranges 1.68 s → 159.53 s (spread 9.995 s). A self-paced
  spoken response is not fixed-length.

That matches the published protocol (Zhao & Rudzicz 2015, ICASSP): rest → stimulus
presented visually **and aurally** → 5 s imagined speech → participant speaks aloud.
Under that reading `speaking_inds[2i]` is the 2 s stimulus/perception state and
`speaking_inds[2i+1]` is the overt production.

**One subject inverts this.** MM16 has pre spread 1.92–4.70 s and post a tight
1.96–2.61 s — the opposite pattern. So the pre/post ordering may not be uniform
across subjects, and this is not yet proven.

**Status: UNRESOLVED, and it is a naming question, not a data question.** The
segment is well defined and the cache is correct for whatever that segment is; what
is uncertain is whether "spoken" is the right name for it. It cannot be settled from
scalp EEG here — see §3, which disqualifies the obvious physiological test — and the
post-thinking onsets exist only in `epoch_inds.mat`, available for 7 of 14 subjects.
Resolving it needs the KaraOne documentation or the authors' own MATLAB stimulus
code, exactly as the ds003626 condition swap was settled in S0-PRE-A.

**Do not describe any result on the `spoken` caches as overt speech until this is
resolved.** If the pre-thinking segment is the stimulus, an "imagined vs spoken"
contrast is really *imagined vs listening*, which is a far easier and entirely
different claim.

## 3. Q2 — the channel named `EMG` is a state marker, and it is inside our caches

The obvious way to settle §2 is myographic: overt production drives large 20–45 Hz
muscle activity, listening does not. KaraOne ships a channel named `EMG`, so this
looked cheap. It is not usable.

`EMG` is a near-DC channel of order 1.5e-2 V — about a thousand times scalp-EEG
amplitude — whose **level steps with the trial segment**:

| subject | clearing | pre | thinking | post | separation, thinking vs clearing |
|---|---|---|---|---|---|
| MM05 | 1.478e-2 | 1.396e-2 | 2.113e-2 | 1.400e-2 | **793 SD** |
| MM12 | 1.862e-2 | 1.764e-2 | 2.602e-2 | 1.768e-2 | **108 SD** |
| MM16 | 1.687e-2 | 1.594e-2 | 2.417e-2 | 1.590e-2 | **39 SD** |

Separation is `|mean(thinking) − mean(clearing)|` in units of the across-trial SD of
clearing. The median **scalp** channel scores 0.04–0.09 SD. Rectified 20–200 Hz, the
channel reads a flat 4.2× clearing across the whole thinking window in 7 of 7
subjects, switching on and off exactly at the segment boundaries — a step function,
not a muscle burst.

Whatever this channel is (trigger line, state code, or a railed amplifier), it
carries no myographic information and its value **is** the segment label.

### Why this matters beyond the naming question

`EMG` is picked as an EEG channel by `mne.pick_types(..., eeg=True)` and is present
in the caches. All KaraOne caches carry 68 channels: 62 scalp + `VEO`, `HEO`, `EKG`,
`EMG`, `M1`, `M2`. **`karaone_speech-vs-rest_4.0s_128.0hz_1.0-45.0` has the same 68
channels**, and Route B's two classes are exactly `clearing` (rest) and `thinking`
(speech) — the two segments this channel separates by 39–793 SD.

This is a candidate direct label leak in the project's strongest result
(0.881 EEGNet / 0.958 Riemannian LOSO). Two things partially mitigate it and neither
is sufficient to dismiss it:

- The cache pipeline high-passes at 1 Hz **before** re-referencing, so the DC offset
  itself is removed. But the channel's broadband variance also differs by segment
  (SD 1.86e-4 during thinking vs 3.85e-5 during clearing, a 4.8× ratio), and that
  survives a high-pass.
- CAR is applied *after* filtering, so the DC step is not smeared across channels.
  It would be if the order were reversed.

**This is not a finding that the Route B number is wrong.** It is a specific,
testable mechanism that must be excluded before that number is quoted. It is exactly
what S2 control **C2** (channel-subset decoding) was written to catch, and it
sharpens C2 into a decisive test rather than an exploratory one:

> Re-run Route B (a) with `EMG`, `EKG`, `VEO`, `HEO` dropped, and (b) on `EMG` alone.
> If `EMG` alone decodes near ceiling, the channel is the result. If dropping the
> four auxiliaries leaves 0.88–0.96 intact, the result survives its most likely
> artifact explanation and is considerably better defended than before.

No cache was modified in response to this. Changing the channel set would silently
alter preprocessing and break comparability with the 24 logged runs, which
`PROTOCOL.md` forbids. The four new caches keep the existing 68-channel convention so
that the S2 control measures a channel effect and not a preprocessing change.

## 4. Consequence for the spoken cache window

Chosen: **`tmin=0.0, tmax=2.0`** for `karaone_spoken_all`.

The spoken segment is ~2.0 s and the imagined segment ~5.0 s, so no single window
suits both. Reusing the existing 0–5.0 s window would run 3 s past the end of the
segment and straight through the thinking period, making an imagined-vs-spoken
contrast trivially separable for the wrong reason.

Both caches start at `tmin=0.0` at the same 128 Hz, so the 5 s imagined cache can be
cropped to `[0, 2.0]` by array slicing alone — no rebuild — whenever a
length-matched comparison is wanted. `tests/test_cache.py::
test_spoken_window_is_a_prefix_of_the_imagined_window` asserts this stays true.

Cost of the 2.0 s choice: 6 of 7 subjects have a handful of trials whose
pre-thinking segment is 15–79 ms shorter than 2.0 s. The 17–61 ms gap before
thinking absorbs most of that; worst case a few trials include ~60 ms of the
thinking window. Trimming to 1.9 s would remove the bleed entirely at the cost of
the clean prefix-crop property; 2.0 s was judged the better trade.

## 5. sub-MM20's spoken events are corrupt — the spoken cache has 13 subjects

`karaone_spoken_all_t0.0-2.0_128.0hz_1.0-45.0` covers **13 subjects, not 14**.
MM20 is absent because MNE refuses to epoch it: *"Event time samples were not
unique."*

| subject | condition | events | unique onsets | colliding onsets |
|---|---|---|---|---|
| MM20 | spoken | 132 | **92** | **40** |
| MM20 | imagined | 132 | 132 | 0 |
| MM19, MM05 | both | 132 / 165 | all unique | 0 |

Forty of MM20's spoken onsets carry **two different prompts at the same sample** —
e.g. sample 639454 is labelled both `spoken//m/` and `spoken//piy/`, sample 653754
both `spoken//diy/` and `spoken//n/`. Its imagined events are clean, which is why
the imagined cache keeps all 14 subjects and only the spoken build lost one.

**Not repaired, deliberately.** Nothing in the events file identifies which of the
two colliding prompts was actually presented, so any de-duplication would invent a
label. The subject is dropped instead, and the loss is asserted rather than left
implicit: `tests/test_cache.py::
test_spoken_cache_is_missing_only_mm20_and_the_others_are_intact` compares the
subject sets directly, so a silent 13-vs-14 cannot make an imagined-vs-spoken
comparison quietly unbalanced.

**This is a third instance of `speaking_inds` not being uniformly structured.**
`karaone_to_bids.py` assumes 2N cells alternating [pre-thinking, post-thinking].
MM16 inverts which of the pair is fixed-length (§2), and MM20's even-indexed picks
collide outright. If that assumption is wrong for some subjects, the even-indexed
selection is not reliably "the pre-thinking segment" for all 14 — which is a second,
independent reason to resolve §2 before naming anything on these caches "spoken".
The onsets needed to check it live in `epoch_inds.mat`, which survives for 7 of 14
subjects and **not** for MM20.

## 6. What to do next, in priority order

1. **Run S2 C2 with the auxiliary channels dropped** (§3). It is cheap, uses the
   existing cache, and decides whether the headline Route B number survives its most
   likely artifact explanation.
2. **Settle the `spoken` naming from the authors' stimulus code** (§2), as S0-PRE-A
   did for ds003626. Until then no result on a `spoken` cache may be called overt
   speech.
3. **Do not use the spoken cache for a 14-subject paired comparison** (§5) without
   dropping MM20 from the imagined side too.
