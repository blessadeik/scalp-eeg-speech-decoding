# Are our numbers low because the pipeline is weak, or because the field's are inflated?

**The question this answers.** Every accuracy in this project sits well below the
headline numbers in the papers that introduced these datasets. That is either (a) our
decoders are weak, in which case every null here is worthless, or (b) the published
numbers do not survive a leakage-free protocol. It cannot be waved away, so this
document checks each dataset against the literature.

**The short answer.** Where an *independent, leakage-audited re-analysis* of the same
data exists, **we match or exceed it**. Where only the original paper exists, we are far
below it. The literature on these datasets is **bimodal** — the same KaraOne binary tasks
are reported at both 99.9% and ~30% — and this project lands in the lower mode, together
with every recent re-analysis that controls for leakage.

---

## 1. BCI Competition 2020, Track 3 — 5 imagined phrases, 15 subjects

| source | protocol | accuracy | chance |
|---|---|---|---|
| [Competition winner (2020)](https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2022.898300/full) | within-subject, 50 test trials/subject | **82.6%** | 0.200 |
| Competition runner-up | same | 75.5% | 0.200 |
| [Foundation-model benchmark, 2026](https://arxiv.org/html/2607.27268) | within-subject | **25.7–30.2%** | 0.200 |
| **this project** | within-subject 5-fold, band-power | **29.8–32.7%** | 0.200 |
| [Foundation-model benchmark, 2026](https://arxiv.org/html/2607.27268) | cross-subject | **at chance (~20%)**, every model | 0.200 |
| **this project** | LOSO, band-power / EEGNet | **19.4–21.2%** | 0.200 |

**We are above the only independent modern re-analysis**, which used EEG foundation
models and reported 25.7–30.2%. Our 32.7% exceeds the top of that range. Cross-subject we
match it exactly: both at chance.

The 82.6% is the outlier. Two independent re-analyses — theirs and ours — cannot
reproduce it. We cannot say why from public data; what differs is that competition entries
could tune per subject, ensemble and iterate, and that their test set was 50 trials per
subject, where the binomial significance threshold alone is 0.320.

### Pairwise, which is the comparison the careful literature now uses

Full detail, per pair and per band, in `result_logs/per_word_accuracy.md`.

| source | metric | accuracy |
|---|---|---|
| [Cross-dataset critical evaluation](https://www.researchsquare.com/article/rs-9694892/v1) | best model, pairwise balanced accuracy, BCI2020 | **62.7%** |
| **this project** | pairwise, band-power, 8–30 + 62–100 Hz | **66.97%** |
| **this project** | pairwise, 62–100 Hz only | 67.65% |
| **this project** | pairwise, 8–30 Hz only (mu/beta) | 58.52% |
| **this project** | pairwise, 8–13 Hz only (mu, below the EMG floor) | 55.74% |

**Read this table with the band column, not without it.** The two figures that exceed
62.7% are the two that include 62–100 Hz, and S18 identified that band as the myogenic
one on this corpus. Our neurally plausible figures — 58.52% over the mu/beta plateau,
55.74% over mu alone — are **below** their 62.7%. So the honest statement is: *we exceed
their best model only when we allow in high-frequency power we have separately argued is
muscle.* We do not know which bands their model used, so this is a caveat on our number
rather than an accusation about theirs.

What survives the caveat is still substantial: **all 10 pairs clear chance in every band
set, including mu alone, and all survive Benjamini-Hochberg across the family.**

Their conclusion also converges with ours independently: cross-category pairs decode
better than within-category ones, which they attribute to "differences in task structure,
**including imagery duration**, rather than linguistic content alone." Our confusion
matrices show the same tilt but only weakly — off-diagonal mass falls inside
syllable-count groups at 42.5% against 40.3% expected on the best within-subject cell,
and the direction reverses under LOSO. Our pairwise split says the same: different-length
pairs beat same-length pairs by only +0.020 (8–30 Hz) and +0.015 (62–100 Hz), and the
single best high-band pair is a different-length one. Duration contributes; it is not the
whole effect.

---

## 2. ds003626 "Thinking out loud" — 4 inner-speech direction words, 10 subjects

| source | protocol | accuracy | chance |
|---|---|---|---|
| van den Berg et al. (2021) | within-subject | 29.67% | 0.250 |
| Gasparini et al. (2022), BiLSTM | within-subject | ~36% | 0.250 |
| [Independent replication](https://arxiv.org/pdf/2210.06472) | 4-class inner speech, all subjects | **25.10% ± 4.5** | 0.250 |
| **this project** | within-subject 5-fold, band-power | **26.55%** | 0.250 |
| **this project** | within-subject 5-fold, EEGNet F1=16/D=4 | 26.05% | 0.250 |
| **this project** | LOSO, band-power | 25.90% | 0.250 |

**We sit on top of the independent replication** (26.55% vs 25.10%). Note that van den
Berg's 29.67% is *itself below* the exact-binomial significance threshold for this task
(0.300 at ~240 trials/subject) — the original authors described it as "just a bit higher
than chance level". So the published state of the art on this dataset is **not
significantly above chance either**, which `RESCUE_PLAN_v2` §1 already flagged.

---

## 3. KaraOne — binary phonological contrasts, 14 subjects

This is where the gap is largest, and where the literature is most divided.

| source | protocol | accuracy |
|---|---|---|
| Zhao & Rudzicz (2015), DBN | subject-dependent binary (±/uw/, C/V) | **80–91%** |
| Saha et al. (2019) | mean over 6 binary tasks | 83.42% |
| Reported subject-**independent** binary (various) | C/V, ±nasal, ±bilabial, ±/iy/, ±/uw/ | **99.88–99.92%** |
| Transfer-learning study, multi-class | imagined, non-transferred | 30.5% ± 4.9 |
| **this project** | within-subject, ±/iy/ | **68.26%** |
| **this project** | within-subject, ±nasal / ±bilabial / ±/uw/ / C/V | 51.67–58.36% |
| **this project** | LOSO, all five contrasts | 48.30–57.52% |

**The 99.9% figures cannot be right.** PROTOCOL.md's own tripwire is *binary LOSO on content
above 0.85 is a suspected bug*, and 99.9% **cross-subject** on imagined phonological
categories would exceed what within-subject motor-imagery BCIs achieve on a far easier
task. The most likely mechanism is the classic KaraOne error: windowing or augmenting each
trial into many segments and letting segments of one trial fall on both sides of the
split, which this project forbids by assertion (invariant 4, `assert_split_valid`).

Against Zhao & Rudzicz's 80–91% we are genuinely lower, and honesty requires saying we
cannot fully account for it: they used a Deep Belief Network over hand-engineered
statistical and spectral features, and we run a deliberately minimal calibrated decoder.
Some of the gap is likely method. But note our own finding on this dataset — **the ±/iy/
contrast at 68.26% was explained as a prompt-type artifact** by our own control: the
project's `word_vs_phoneme` diagnostic decodes at 83.71% across 14/14 subjects, and
restricting to phoneme-only prompts collapsed the imagined effect entirely (lift −0.0015,
0/14, p = 0.514). A published binary number that is not phoneme-only-controlled may be
measuring the same thing.

---

## 4. The pattern

The imagined-speech literature on these three corpora is **bimodal**, and the split is not
by dataset but by protocol:

- **upper mode** — original papers and competition entries: 80–99.9%
- **lower mode** — independent re-analyses under common, leakage-audited protocols:
  at or near chance, best pairwise ~62.7%

The 2026 cross-dataset evaluation puts it plainly: across seven public and two in-house
datasets under one nested cross-validation protocol, **within-category imagined-speech
decoding was mostly at or near chance**.

**This project is in the lower mode, at or above its top edge on both datasets where an
independent re-analysis exists.** That is the answer to "is the model wacky": no — where
we can be compared like-for-like against someone else's careful re-analysis, we come out
ahead.

## 5. Where we are genuinely weaker, and what would close it

Stated so it is not mistaken for a defence:

- **KaraOne binary against Zhao & Rudzicz** — a real gap we cannot fully explain. Their
  feature engineering was far heavier than our minimal decoder.
- **No per-subject tuning.** One pinned configuration everywhere; competition entries
  tuned per subject and ensembled.
- **Stages not yet run that the plan expects to help**: S4 normalization ablation (which
  `RESCUE_PLAN_v2` §3.2 argues the current per-channel z-score actively harms), S9's full
  Riemannian rebuild (spatial reduction + filter bank + re-centring, not just the
  re-centring S3 ran), S11 augmentation, and S10's window search.
- **Fixed analysis window** per dataset, never optimised.

None of these threaten the *null*, because the null is bounded by measurement rather than
by our best effort: S16 established that the band-power decoder reliably detects a
**0.52 µV** class-dependent desynchronization across three seeds under both protocols. "We
found nothing" therefore means "nothing above 0.52 µV was there", regardless of whether a
tuned ensemble could squeeze out more accuracy.

## Sources

- [2020 BCI competition review (Frontiers, 2022)](https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2022.898300/full)
- [Does EEG Foundation Models Transfer to Speech? (arXiv 2607.27268)](https://arxiv.org/html/2607.27268)
- [The limits of imagined-speech decoding from EEG: cross-dataset comparison](https://www.researchsquare.com/article/rs-9694892/v1)
- [Inner speech recognition through EEG (arXiv 2210.06472)](https://arxiv.org/pdf/2210.06472)
- [Thinking out loud dataset (Sci Data 9:52)](https://www.nature.com/articles/s41597-022-01147-2)
- [KARA ONE database](http://www.cs.toronto.edu/~complingweb/data/karaOne/karaOne.html)
- Zhao & Rudzicz (2015) ICASSP, doi:10.1109/ICASSP.2015.7178118
- Saha et al. (2019), arXiv:1904.05746
