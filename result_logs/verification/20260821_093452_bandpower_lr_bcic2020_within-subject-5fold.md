# Verification -- `20260821_093452_bandpower_lr_bcic2020_within-subject-5fold`

**OVERALL: ARTIFACT**

`pairwise_Help-me_vs_Stop` | within-subject-5fold | bandpower_lr | accuracy **0.5804** against a chance of 0.500 and a per-subject threshold of 0.569

## Failures, first and unsoftened

- **Gate 3 (external replication) FAILED** -- lift +0.0577 here; on other corpora karaone +0.0132, inner_speech +0.0087 -- same sign on ['karaone', 'inner_speech'] but none reaches half this magnitude, so the effect is corpus-specific
- **Gate 4 (physiological plausibility) FAILED** -- the dominant band is 30-45 Hz at 0.6575 -- the myogenic profile, not a mu/beta desynchronization
- **Gate 5 (adversarial control decoders) FAILED** -- control decoder(s) that should fail cleared the 0.569 threshold: band_30_45_only 0.6575 -- name this confound in any report of the parent result

## The seven gates

| # | gate | verdict | what it found |
|---|---|---|---|
| 1 | shuffle control | PASS | observed 0.5804 > null p95 0.5126 over 200 draws, null mean 0.4906 not above chance (deflated, which is expected under a within-subject k-fold) |
| 2 | cache integrity and split stability | PASS | 4 seeds span 0.0154 against a 2 SD tolerance of 0.1116 |
| 3 | external replication | **FAIL** | lift +0.0577 here; on other corpora karaone +0.0132, inner_speech +0.0087 -- same sign on ['karaone', 'inner_speech'] but none reaches half this magnitude, so the effect is corpus-specific |
| 4 | physiological plausibility | **FAIL** | the dominant band is 30-45 Hz at 0.6575 -- the myogenic profile, not a mu/beta desynchronization |
| 5 | adversarial control decoders | **FAIL** | control decoder(s) that should fail cleared the 0.569 threshold: band_30_45_only 0.6575 -- name this confound in any report of the parent result |
| 6 | graceful degradation | PASS | channels 0.5804 -> 0.5675, trials 0.5804 -> 0.5490 at 25% retained |
| 7 | ordering sanity | PASS | within-subject 0.5804 > LOSO 0.5271, margin +0.0533 |

## Before and after

| | accuracy |
|---|---|
| as logged | 0.5804 |
| reconstructed from provenance | 0.5804 |
| its own shuffled null (mean) | 0.4906 |
| null 95th percentile | 0.5126 |
| same pipeline, cross-subject | 0.5271 |

The reconstruction is asserted equal to the logged value before any gate runs. A gate battery applied to a pipeline that does not reproduce the run would be auditing a different experiment.

## What to report

**Do not report this as a positive result.** At least one gate failed, and the failure names a mechanism rather than a doubt. The number may still be reported as what it is -- the output of a pipeline with a named confound -- but not as evidence of decoding.
  - gate 3: lift +0.0577 here; on other corpora karaone +0.0132, inner_speech +0.0087 -- same sign on ['karaone', 'inner_speech'] but none reaches half this magnitude, so the effect is corpus-specific
  - gate 4: the dominant band is 30-45 Hz at 0.6575 -- the myogenic profile, not a mu/beta desynchronization
  - gate 5: control decoder(s) that should fail cleared the 0.569 threshold: band_30_45_only 0.6575 -- name this confound in any report of the parent result

## Provenance

Audited run `20260821_093452_bandpower_lr_bcic2020_within-subject-5fold`, cache `bcic2020_imagined5_128.0hz_1.0-45.0`, git `16ca5c7a9ac3`, seed 42. Verification took 104 s and did not modify the audited run.
