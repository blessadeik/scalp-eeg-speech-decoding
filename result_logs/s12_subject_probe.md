# S12a -- the subject-identity probe

**The question.** Three corpora, six alignment variants, a corrected
calibration curve and a seven-gate audit all say word content does not
transfer across subjects. None of them says WHY. Two very different
worlds produce that same null:

- **A.** Subject shift dominates. The word signal is buried under
  between-person variance and domain adaptation is the lever.
- **B.** The shift is gone and there is still no shared word structure.

Task accuracy is at chance in both. Asking the same features a different
question -- *how well do you identify WHO this is?* -- separates them.

## Verdict -- and it differs by corpus, which is the finding

An earlier draft of this report concluded flatly that "alignment
never removed the shift". That is true of two corpora and FALSE of
the third, and flattening them would have hidden the one
informative cell in the grid.

**BCIC2020-3** -- subject-ID 0.9625 raw -> 0.5328 at after_RA (+0.4297), still 8x the 0.0667 chance level. Task over the same stages 0.2080 -> 0.2052 (-0.0028).

  **This is the informative cell.** Riemannian re-centring
  removed a large fraction of the recoverable subject
  identity here, and the task did not move. That is the
  first partial evidence in this project for world B: less
  of the shift, and still no word signal. It is PARTIAL
  because identity is reduced, not abolished -- see the
  ambiguity below before leaning on it.

**ds003626 inner** -- subject-ID 0.9955 raw -> 0.9987 at after_EA_transductive (-0.0031), still 10x the 0.1000 chance level. Task over the same stages 0.2453 -> 0.2539 (+0.0086).

  **Every alignment variant made subject identity MORE
  decodable here, not less.** Whatever the whitening did to
  this corpus, it did not reduce between-person structure;
  if anything it sharpened it. This corpus's null therefore
  says nothing about world A versus world B -- it bounds
  the METHOD, and the method did the opposite of its job.

**KaraOne imagined** -- subject-ID 0.9698 raw -> 0.9282 at after_RA (+0.0417), still 13x the 0.0714 chance level. Task over the same stages 0.2390 -> 0.2771 (+0.0381).

  Alignment barely touched identity here, so this corpus's
  null says nothing about world A versus world B. It bounds
  the METHOD: what was applied did not do the thing it was
  applied to do.

### Did the transform remove SUBJECT information, or all of it?

A drop in subject-ID has two readings:

1. the transform removed SUBJECT information specifically, which is
   what it was for; or
2. it destroyed information generally, subject and task alike, and
   identity fell because everything did.

Cross-subject task accuracy cannot arbitrate -- it sits at chance
before and after, so there is nothing there to lose. WITHIN-SUBJECT
task accuracy can: a transform that preserved task-relevant
structure keeps it, one that flattened the features drags it down
too. It is measured on the same feature matrix the probe used.

| corpus | stage | subject-ID | task WITHIN-subject | task chance |
|---|---|---|---|---|
| BCIC2020-3 | raw | 0.9625 | **0.2980** | 0.200 |
| BCIC2020-3 | after_EA_transductive | 0.9738 | **0.3270** | 0.200 |
| BCIC2020-3 | after_EA_inductive20 | 0.9405 | **0.3273** | 0.200 |
| BCIC2020-3 | after_RA | 0.5328 | **0.3215** | 0.200 |
| ds003626 inner | raw | 0.9955 | **0.2537** | 0.250 |
| ds003626 inner | after_EA_transductive | 0.9987 | **0.2672** | 0.250 |
| ds003626 inner | after_EA_inductive20 | 0.9996 | **0.2402** | 0.250 |
| ds003626 inner | after_RA | 1.0000 | **0.2561** | 0.250 |
| KaraOne imagined | raw | 0.9698 | **0.2622** | 0.250 |
| KaraOne imagined | after_EA_transductive | 0.9784 | **0.2869** | 0.250 |
| KaraOne imagined | after_EA_inductive20 | 0.9526 | **0.2815** | 0.250 |
| KaraOne imagined | after_RA | 0.9282 | **0.2872** | 0.250 |

**BCIC2020-3 resolves.** Within-subject task accuracy goes 0.2980 -> 0.3215 (+0.0235) across the same stages where subject-ID fell +0.4297.

  Task-relevant structure SURVIVED the transform while
  subject identity did not, so reading 1 holds: the
  reduction was specific to subject information rather
  than a general flattening. **That makes this the
  strongest evidence in the project for world B** --
  much of the shift was removed and no cross-subject
  word signal appeared. It is still not proof, because
  identity was reduced rather than abolished (it
  remains 8x chance).

## The pairing -- WHO versus WHAT at each stage

Task accuracy is LOSO band-power over the 8-30 Hz plateau, read from
S3's alignment ablation rather than recomputed: same corpora, same
alignment modes, same decoder, same band.

| corpus | stage | subject-ID | x chance | task (LOSO) | task thr | subj above |
|---|---|---|---|---|---|---|
| BCIC2020-3 | raw | **0.9625** | 14.4x | 0.2080 | 0.235 | 3/15 |
| BCIC2020-3 | after_EA_transductive | **0.9738** | 14.6x | 0.2013 | 0.235 | 1/15 |
| BCIC2020-3 | after_EA_inductive20 | **0.9405** | 14.1x | 0.2122 | 0.235 | 3/15 |
| BCIC2020-3 | after_RA | **0.5328** | 8.0x | 0.2052 | 0.235 | 2/15 |
| ds003626 inner | raw | **0.9955** | 10.0x | 0.2453 | 0.305 | 0/10 |
| ds003626 inner | after_EA_transductive | **0.9987** | 10.0x | 0.2539 | 0.305 | 0/10 |
| ds003626 inner | after_EA_inductive20 | **0.9996** | 10.0x | 0.2440 | 0.305 | 0/10 |
| ds003626 inner | after_RA | **1.0000** | 10.0x | 0.2462 | 0.305 | 0/10 |
| KaraOne imagined | raw | **0.9698** | 13.6x | 0.2390 | 0.367 | 0/14 |
| KaraOne imagined | after_EA_transductive | **0.9784** | 13.7x | 0.2780 | 0.367 | 2/14 |
| KaraOne imagined | after_EA_inductive20 | **0.9526** | 13.3x | 0.2631 | 0.367 | 1/14 |
| KaraOne imagined | after_RA | **0.9282** | 13.0x | 0.2771 | 0.367 | 2/14 |

Subject-ID chance is 1/n_subjects: BCIC2020-3 0.0667, ds003626 inner 0.1000, KaraOne imagined 0.0714.

## What this changes

**It makes the DANN half of S12 worth building, which it was not
before.** The prior going in was that adversarial adaptation would find
nothing, because alignment had found nothing. That reasoning is now
broken: alignment found nothing *because it never removed the shift*.
DANN optimises directly against subject identity rather than merely
whitening covariance, so it can do what EA and RA demonstrably do not.

The experiment that follows is well posed for the first time:

1. Drive subject-ID down with DANN and confirm it actually falls -- if
   it does not, that is a null about DANN's training, not about the
   data, and it must not be reported as the latter.
2. Watch the task accuracy while it falls. If the task rises as
   identity falls, the shift really was burying the signal. If identity
   reaches chance and the task does not move, THAT is world B -- the
   mechanistic null this project has been claiming without having
   earned it.

**It also qualifies S3 in the manuscript.** S3 currently reads as
"alignment does not rescue the null". That stays true, but the report
should say what the probe shows: the alignment did not do the thing it
was applied to do, so its null bounds the method rather than the brain.

## Limits

- **Band-power features, 8-30 Hz.** The probe measures identity in the
  representation the task decoder actually sees, which is the right
  target, but a different feature set could carry identity differently.
- **The probe is a linear model.** It measures LINEARLY decodable
  identity. A representation could hide identity from a linear probe
  and still leak it to a non-linear one, so the numbers are a lower
  bound on how much is present.
- **No DANN stage yet.** The two rows that would settle world A versus
  world B are not run.
- **Trial-level accuracy, not subject-level.** There is one classifier
  over everyone and the unit is the trial, so the usual per-subject
  threshold and group test do not apply; the comparison is against
  1/n_subjects.

## Provenance

`scripts/subject_id_probe.py` -> `s12_subject_probe_cells.json` (12 cells, 315 s). Seed 42, `OMP_NUM_THREADS=4`, 3 pooled blocks. The split holds the same contiguous block out of EVERY subject at once; a random split would let within-session drift stand in for identity and inflate the very number being measured.
