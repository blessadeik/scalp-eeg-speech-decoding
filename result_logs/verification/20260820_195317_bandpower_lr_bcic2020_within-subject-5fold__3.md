# Verification -- `20260820_195317_bandpower_lr_bcic2020_within-subject-5fold__3`

**OVERALL: ARTIFACT**

`pairwise_Stop_vs_Thank-you` | within-subject-5fold | bandpower_lr | accuracy **0.5721** against a chance of 0.500 and a per-subject threshold of 0.569

## Failures, first and unsoftened

- **Gate 4 (physiological plausibility) FAILED** -- the dominant band is 30-45 Hz at 0.6917 -- the myogenic profile, not a mu/beta desynchronization
- **Gate 5 (adversarial control decoders) FAILED** -- control decoder(s) that should fail cleared the 0.569 threshold: band_30_45_only 0.6917 -- name this confound in any report of the parent result

## The seven gates

| # | gate | verdict | what it found |
|---|---|---|---|
| 1 | shuffle control | PASS | observed 0.5721 > null p95 0.5159 over 200 draws, null mean 0.4912 not above chance (deflated, which is expected under a within-subject k-fold) |
| 2 | cache integrity and split stability | PASS | 4 seeds span 0.0125 against a 2 SD tolerance of 0.1100 |
| 3 | external replication | PASS | lift +0.0721 here reproduces at comparable magnitude on ['bcic2020'] |
| 4 | physiological plausibility | **FAIL** | the dominant band is 30-45 Hz at 0.6917 -- the myogenic profile, not a mu/beta desynchronization |
| 5 | adversarial control decoders | **FAIL** | control decoder(s) that should fail cleared the 0.569 threshold: band_30_45_only 0.6917 -- name this confound in any report of the parent result |
| 6 | graceful degradation | PASS | channels 0.5721 -> 0.5348, trials 0.5721 -> 0.5453 at 25% retained |
| 7 | ordering sanity | PASS | within-subject 0.5721 > LOSO 0.5121, margin +0.0600 |

## Before and after

| | accuracy |
|---|---|
| as logged | 0.5721 |
| reconstructed from provenance | 0.5721 |
| its own shuffled null (mean) | 0.4912 |
| null 95th percentile | 0.5159 |
| same pipeline, cross-subject | 0.5121 |

The reconstruction is asserted equal to the logged value before any gate runs. A gate battery applied to a pipeline that does not reproduce the run would be auditing a different experiment.

## What to report

**Do not report this as a positive result.** At least one gate failed, and the failure names a mechanism rather than a doubt. The number may still be reported as what it is -- the output of a pipeline with a named confound -- but not as evidence of decoding.
  - gate 4: the dominant band is 30-45 Hz at 0.6917 -- the myogenic profile, not a mu/beta desynchronization
  - gate 5: control decoder(s) that should fail cleared the 0.569 threshold: band_30_45_only 0.6917 -- name this confound in any report of the parent result

## Provenance

Audited run `20260820_195317_bandpower_lr_bcic2020_within-subject-5fold__3`, cache `bcic2020_imagined5_256.0hz_1.0-100.0`, git `243d3643ab23`, seed 42. Verification took 98 s and did not modify the audited run.
