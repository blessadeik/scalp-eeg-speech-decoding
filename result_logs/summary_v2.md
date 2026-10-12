# Results summary v2 — exact binomial thresholds and group-level tests

Generated 2026-08-19 09:22 by `scripts/restat_existing.py` at git `31ec807` from 260 run JSONs in `result_logs/runs/`.
Regenerate with `python scripts/restat_existing.py`. The run JSONs are the source of truth and are never modified.

## How to read this table

- **All thresholds are EXACT binomial** (Combrisson & Jerbi 2015, doi:10.1016/j.jneumeth.2015.01.010). Their published lookup table uses a normal approximation that is anticonservative at small n — e.g. at n=20, 4 classes it gives 0.40 where the exact value is 0.45. We report exact everywhere.
- **`sig_thr(pooled)`** is computed at the summed n across folds. It is the bar the RUN MEAN must clear.
- **`sig_thr(per-subj)`** is computed at the median per-subject n and is the (higher) bar an INDIVIDUAL subject must clear. **`#>thr`** counts subjects against their own fold's n, not against the pooled bar.
- These two differ a lot at small per-subject n. For the KaraOne binary contrasts planned in S6 the per-subject thresholds (~0.60–0.72) sit *above* the target range in RESCUE_PLAN_v2 §7, so significance there can only come from the **group-level test across subjects**, never from counting individually-significant subjects. A reader who does not know that will mistake the contrast battery for another null result.
- **`Wilcoxon p`** is one-sided (greater than chance) across subjects. **`95% CI`** is a BCa bootstrap interval on the mean (10,000 resamples).
- **`condition`** for ds003626 is resolved from the condition CODE in the cache name via `result_logs/label_corrections.json`, **not** from the run's stored task string. S0-PRE-A established that cond0 and cond1 were transposed for the entire project: **cond0 = pronounced (overt), cond1 = inner**. Runs logged before 2026-07-30 name the wrong condition in their own `task` field.

## The one-paragraph reading

Inner-speech 4-class word decoding is **at chance even within subject** — the easiest setting available, with the most trials. The pipeline is not broken: overt (pronounced) speech decodes above threshold on the same subjects, window and model, which is the positive control. Coarse speech-vs-rest state generalizes across unseen subjects at 0.88–0.96. That state-vs-content dissociation is the finding.

- best **inner, within-subject**: 0.981 vs threshold 0.266 — TRIPWIRE within-subject 4-class > 0.55 — audit before quoting (`20260801_000833_bandpower_lr_inner_speech_within-subject-5fold`)
- best **inner, LOSO**: 0.825 vs threshold 0.266 — TRIPWIRE 4-class LOSO > 0.40 — audit before quoting (`20260801_000900_bandpower_lr_inner_speech_LOSO`)
- best **pronounced/overt, within-subject**: 0.671 vs threshold 0.272 — TRIPWIRE within-subject 4-class > 0.55 — audit before quoting (`20260731_135236_eegnet_inner_speech_within-subject-5fold`)

## All runs

| run_id | dataset | condition | task | protocol | model | n_subj | n_test | acc | chance | sig_thr(pooled) | sig_thr(per-subj) | #>thr | Wilcoxon p | 95% CI | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20260721_111305_eegnet_inner_speech_LOSO | inner_speech | pronounced | 4class_shuffled_SANITY | LOSO | eegnet | 10 | 1128 | 0.280 ± 0.035 | 0.250 | 0.272 | 0.325 | 1/10 | 0.02246 | [0.261, 0.304] | shuffle control ABOVE its own threshold — one draw, expected ~5% of the time; needs the S0 empirical null |
| 20260727_145403_eegnet_inner_speech_LOSO | inner_speech | pronounced | 4class_action | LOSO | eegnet | 10 | 1128 | 0.244 ± 0.033 | 0.250 | 0.272 | 0.325 | 0/10 | 0.7148 | [0.223, 0.265] | AT CHANCE |
| 20260727_153100_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_action | within-subject-5fold | eegnet | 10 | 1128 | 0.342 ± 0.060 | 0.250 | 0.272 | 0.325 | 6/10 | 0.001953 | [0.307, 0.382] | above chance (6/10 subjects, group p=0.00195) |
| 20260727_155436_eegnet_karaone_LOSO | karaone | — | 4class_action | LOSO | eegnet | 14 | 696 | 0.258 ± 0.046 | 0.250 | 0.279 | 0.375 | 0/14 | 0.1546 | [0.233, 0.283] | AT CHANCE |
| 20260727_162658_eegnet_karaone_within-subject-5fold | karaone | — | 4class_action | within-subject-5fold | eegnet | 14 | 696 | 0.262 ± 0.058 | 0.250 | 0.279 | 0.375 | 1/14 | 0.2112 | [0.232, 0.293] | AT CHANCE |
| 20260727_214016_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_cue | within-subject-5fold | eegnet | 10 | 1128 | 0.286 ± 0.040 | 0.250 | 0.272 | 0.325 | 2/10 | 0.01172 | [0.256, 0.307] | above chance (2/10 subjects, group p=0.0117) |
| 20260727_214559_eegnet_inner_speech_LOSO | inner_speech | pronounced | 4class_cue | LOSO | eegnet | 10 | 1128 | 0.252 ± 0.019 | 0.250 | 0.272 | 0.325 | 0/10 | 0.5293 | [0.241, 0.265] | AT CHANCE |
| 20260728_115049_eegnet_karaone_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | eegnet | 14 | 3826 | 0.881 ± 0.138 | 0.500 | 0.514 | 0.553 | 14/14 | 0.0004837 | [0.796, 0.943] | above chance (14/14 subjects, group p=0.000484) |
| 20260728_140137_eegnet_karaone_within-subject-5fold | karaone_route_b | — | speech-vs-rest | within-subject-5fold | eegnet | 14 | 3826 | 0.980 ± 0.014 | 0.500 | 0.514 | 0.553 | 14/14 | 0.0004851 | [0.972, 0.987] | above chance (14/14 subjects, group p=0.000485) |
| 20260728_152259_eegnet_karaone_route_b_LOSO | karaone_route_b | — | 2class_shuffled_SANITY | LOSO | eegnet | 14 | 3826 | 0.491 ± 0.035 | 0.500 | 0.514 | 0.553 | 1/14 | 0.8089 | [0.471, 0.508] | shuffle control at chance, as required |
| 20260728_194653_eegnet_inner_speech_LOSO | inner_speech | inner | 4class_action | LOSO | eegnet | 10 | 2236 | 0.249 ± 0.012 | 0.250 | 0.266 | 0.300 | 0/10 | 0.6055 | [0.240, 0.255] | AT CHANCE |
| 20260728_213209_eegnet_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action | within-subject-5fold | eegnet | 10 | 2236 | 0.239 ± 0.025 | 0.250 | 0.266 | 0.300 | 0/10 | 0.8984 | [0.224, 0.254] | AT CHANCE |
| 20260728_213351_riemann_inner_speech_LOSO | inner_speech | pronounced | 4class_action | LOSO | riemann | 10 | 1128 | 0.248 ± 0.024 | 0.250 | 0.272 | 0.325 | 0/10 | 0.5762 | [0.233, 0.263] | AT CHANCE |
| 20260728_213827_riemann_inner_speech_LOSO | inner_speech | inner | 4class_action | LOSO | riemann | 10 | 2236 | 0.249 ± 0.027 | 0.250 | 0.266 | 0.300 | 0/10 | 0.5 | [0.231, 0.264] | AT CHANCE |
| 20260728_215249_riemann_karaone_LOSO | karaone | — | 4class_action | LOSO | riemann | 14 | 696 | 0.246 ± 0.040 | 0.250 | 0.279 | 0.375 | 0/14 | 0.6886 | [0.220, 0.262] | AT CHANCE |
| 20260728_215905_riemann_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | riemann | 14 | 3826 | 0.958 ± 0.098 | 0.500 | 0.514 | 0.553 | 14/14 | 0.0004767 | [0.850, 0.987] | above chance (14/14 subjects, group p=0.000477) |
| 20260728_225027_eegnet_inner_speech_xparadigm_LOSO | inner_speech_xparadigm | — | mixed-paradigm-direction | LOSO | eegnet | 10 | 3364 | 0.249 ± 0.017 | 0.250 | 0.262 | 0.292 | 0/10 | 0.6152 | [0.238, 0.260] | AT CHANCE |
| 20260729_005413_eegnet_inner_speech_xparadigm_LOSO | inner_speech_xparadigm | — | transfer-imagined->overt | LOSO | eegnet | 10 | 2236 | 0.244 ± 0.023 | 0.250 | 0.266 | 0.300 | 0/10 | 0.8379 | [0.230, 0.258] | AT CHANCE |
| 20260729_012959_eegnet_inner_speech_xparadigm_LOSO | inner_speech_xparadigm | — | transfer-overt->imagined | LOSO | eegnet | 10 | 1128 | 0.268 ± 0.038 | 0.250 | 0.272 | 0.325 | 2/10 | 0.07812 | [0.246, 0.294] | AT CHANCE |
| 20260731_023239_eegnet_inner_speech_LOSO | inner_speech | pronounced | 4class_action | LOSO | eegnet | 10 | 1128 | 0.244 ± 0.033 | 0.250 | 0.272 | 0.325 | 0/10 | 0.7148 | [0.223, 0.265] | AT CHANCE |
| 20260731_031810_eegnet_inner_speech_LOSO | inner_speech | pronounced | 4class_action | LOSO | eegnet | 10 | 1128 | 0.244 ± 0.033 | 0.250 | 0.272 | 0.325 | 0/10 | 0.7148 | [0.223, 0.265] | AT CHANCE |
| 20260731_081315_eegnet_inner_speech_LOSO | inner_speech | pronounced | 4class_action | LOSO | eegnet | 10 | 1128 | 0.244 ± 0.033 | 0.250 | 0.272 | 0.325 | 0/10 | 0.7148 | [0.223, 0.265] | AT CHANCE |
| 20260731_081553_eegnet_karaone_LOSO | karaone | — | 4class_action | LOSO | eegnet | 14 | 696 | 0.243 ± 0.054 | 0.250 | 0.279 | 0.375 | 0/14 | 0.4581 | [0.207, 0.265] | INVALID — observed 0.2426 does not exceed the null's 95th percentile 0.2750 (empirical p=0.500) |
| 20260731_082335_riemann_karaone_LOSO | karaone | — | 4class_action | LOSO | riemann | 14 | 696 | 0.246 ± 0.040 | 0.250 | 0.279 | 0.375 | 0/14 | 0.6886 | [0.220, 0.262] | AT CHANCE |
| 20260731_100855_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_action_C8_baseline | within-subject-5fold | eegnet | 10 | 1128 | 0.342 ± 0.060 | 0.250 | 0.272 | 0.325 | 6/10 | 0.001953 | [0.307, 0.382] | above chance (6/10 subjects, group p=0.00195) |
| 20260731_102859_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_action_C8_c8a_1-8 | within-subject-5fold | eegnet | 10 | 1128 | 0.349 ± 0.068 | 0.250 | 0.272 | 0.325 | 7/10 | 0.001953 | [0.310, 0.395] | above chance (7/10 subjects, group p=0.00195) |
| 20260731_110540_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_action_C8_c8a_8-13 | within-subject-5fold | eegnet | 10 | 1128 | 0.237 ± 0.025 | 0.250 | 0.272 | 0.325 | 0/10 | 0.8975 | [0.223, 0.256] | AT CHANCE |
| 20260731_113248_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_action_C8_c8a_13-20 | within-subject-5fold | eegnet | 10 | 1128 | 0.262 ± 0.040 | 0.250 | 0.272 | 0.325 | 1/10 | 0.2236 | [0.238, 0.287] | AT CHANCE |
| 20260731_115732_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_action_C8_c8a_20-30 | within-subject-5fold | eegnet | 10 | 1128 | 0.256 ± 0.032 | 0.250 | 0.272 | 0.325 | 0/10 | 0.2832 | [0.233, 0.273] | AT CHANCE |
| 20260731_122611_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_action_C8_c8a_30-45 | within-subject-5fold | eegnet | 10 | 1128 | 0.256 ± 0.031 | 0.250 | 0.272 | 0.325 | 1/10 | 0.3164 | [0.240, 0.280] | AT CHANCE |
| 20260731_125155_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_action_C8_c8b_central | within-subject-5fold | eegnet | 10 | 1128 | 0.357 ± 0.073 | 0.250 | 0.272 | 0.325 | 7/10 | 0.001953 | [0.309, 0.400] | above chance (7/10 subjects, group p=0.00195) |
| 20260731_125523_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_action_C8_c8b_peripheral | within-subject-5fold | eegnet | 10 | 1128 | 0.404 ± 0.098 | 0.250 | 0.272 | 0.325 | 8/10 | 0.001953 | [0.340, 0.463] | above chance (8/10 subjects, group p=0.00195) |
| 20260731_130042_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_action_C8_c8b_exg | within-subject-5fold | eegnet | 10 | 1128 | 0.666 ± 0.145 | 0.250 | 0.272 | 0.325 | 10/10 | 0.0009766 | [0.568, 0.751] | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| 20260731_130150_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_action_C8_c8c_reject | within-subject-5fold | eegnet | 10 | 964 | 0.332 ± 0.071 | 0.250 | 0.274 | 0.333 | 4/10 | 0.001953 | [0.294, 0.385] | above chance (4/10 subjects, group p=0.00195) |
| 20260731_131818_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_action_C8_c8d1_drop_flagged | within-subject-5fold | eegnet | 2 | 186 | 0.376 ± 0.018 | 0.250 | 0.306 | 0.333 | 2/2 | n/a | [0.358, 0.376] | mean above pooled threshold but NOT significant at group level |
| 20260731_132113_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_action_C8_c8d2_clean_half | within-subject-5fold | eegnet | 10 | 556 | 0.318 ± 0.060 | 0.250 | 0.282 | 0.367 | 4/10 | 0.009766 | [0.273, 0.349] | above chance (4/10 subjects, group p=0.00977) |
| 20260731_133046_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_action_C8_c8d3_dirty_half | within-subject-5fold | eegnet | 10 | 556 | 0.344 ± 0.078 | 0.250 | 0.282 | 0.367 | 4/10 | 0.00293 | [0.301, 0.398] | above chance (4/10 subjects, group p=0.00293) |
| 20260731_134948_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_action_C8_c8e_exg_eog | within-subject-5fold | eegnet | 10 | 1128 | 0.601 ± 0.167 | 0.250 | 0.272 | 0.325 | 10/10 | 0.0009766 | [0.494, 0.704] | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| 20260731_135052_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_action_C8_c8e_exg_eog_h | within-subject-5fold | eegnet | 10 | 1128 | 0.554 ± 0.169 | 0.250 | 0.272 | 0.325 | 8/10 | 0.0009766 | [0.441, 0.653] | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| 20260731_135144_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_action_C8_c8e_exg_eog_v | within-subject-5fold | eegnet | 10 | 1128 | 0.553 ± 0.166 | 0.250 | 0.272 | 0.325 | 8/10 | 0.0009766 | [0.442, 0.649] | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| 20260731_135236_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_action_C8_c8e_exg_oris | within-subject-5fold | eegnet | 10 | 1128 | 0.671 ± 0.138 | 0.250 | 0.272 | 0.325 | 10/10 | 0.0009766 | [0.584, 0.756] | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| 20260731_135327_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_action_C8_c8e_exg_ref | within-subject-5fold | eegnet | 10 | 1128 | 0.438 ± 0.099 | 0.250 | 0.272 | 0.325 | 9/10 | 0.0009766 | [0.383, 0.508] | above chance (9/10 subjects, group p=0.000977) |
| 20260731_135421_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_action_C8_c8e_exg_cue | within-subject-5fold | eegnet | 10 | 1128 | 0.444 ± 0.136 | 0.250 | 0.272 | 0.325 | 8/10 | 0.0009766 | [0.375, 0.549] | above chance (8/10 subjects, group p=0.000977) |
| 20260731_135716_eegnet_inner_speech_within-subject-5fold | inner_speech | pronounced | 4class_action_C8_c8e_exg_ref | within-subject-5fold | eegnet | 10 | 1128 | 0.438 ± 0.099 | 0.250 | 0.272 | 0.325 | 9/10 | 0.0009766 | [0.383, 0.508] | above chance (9/10 subjects, group p=0.000977) |
| 20260731_211935_eegnet_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTH_k0.00 | within-subject-5fold | eegnet | 10 | 2236 | 0.239 ± 0.025 | 0.250 | 0.266 | 0.300 | 0/10 | 0.8984 | [0.224, 0.254] | AT CHANCE |
| 20260731_220123_eegnet_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTH_k0.00 | LOSO | eegnet | 10 | 2236 | 0.250 ± 0.017 | 0.250 | 0.266 | 0.300 | 0/10 | 0.3594 | [0.240, 0.260] | AT CHANCE |
| 20260731_232124_eegnet_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTH_k0.80 | within-subject-5fold | eegnet | 10 | 2236 | 0.237 ± 0.020 | 0.250 | 0.266 | 0.300 | 0/10 | 0.998 | [0.217, 0.246] | AT CHANCE |
| 20260731_235422_eegnet_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTH_k0.80 | LOSO | eegnet | 10 | 2236 | 0.247 ± 0.018 | 0.250 | 0.266 | 0.300 | 0/10 | 0.7188 | [0.236, 0.257] | AT CHANCE |
| 20260801_000329_bandpower_lr_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTHREF_k0.00 | within-subject-5fold | bandpower_lr | 10 | 2236 | 0.266 ± 0.038 | 0.250 | 0.266 | 0.300 | 1/10 | 0.1104 | [0.244, 0.292] | AT CHANCE |
| 20260801_000345_bandpower_lr_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTHREF_k0.00 | LOSO | bandpower_lr | 10 | 2236 | 0.249 ± 0.025 | 0.250 | 0.266 | 0.300 | 0/10 | 0.5898 | [0.233, 0.264] | AT CHANCE |
| 20260801_000405_bandpower_lr_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTHREF_k0.05 | within-subject-5fold | bandpower_lr | 10 | 2236 | 0.362 ± 0.063 | 0.250 | 0.266 | 0.300 | 7/10 | 0.0009766 | [0.325, 0.402] | above chance (7/10 subjects, group p=0.000977) |
| 20260801_000424_bandpower_lr_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTHREF_k0.05 | LOSO | bandpower_lr | 10 | 2236 | 0.328 ± 0.051 | 0.250 | 0.266 | 0.300 | 7/10 | 0.001953 | [0.298, 0.360] | above chance (7/10 subjects, group p=0.00195) |
| 20260801_000443_bandpower_lr_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTHREF_k0.10 | within-subject-5fold | bandpower_lr | 10 | 2236 | 0.555 ± 0.136 | 0.250 | 0.266 | 0.300 | 10/10 | 0.0009766 | [0.465, 0.633] | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| 20260801_000503_bandpower_lr_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTHREF_k0.10 | LOSO | bandpower_lr | 10 | 2236 | 0.456 ± 0.115 | 0.250 | 0.266 | 0.300 | 9/10 | 0.0009766 | [0.384, 0.524] | TRIPWIRE 4-class LOSO > 0.40 — audit before quoting |
| 20260801_000525_bandpower_lr_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTHREF_k0.20 | within-subject-5fold | bandpower_lr | 10 | 2236 | 0.788 ± 0.169 | 0.250 | 0.266 | 0.300 | 10/10 | 0.0009766 | [0.671, 0.879] | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| 20260801_000557_bandpower_lr_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTHREF_k0.20 | LOSO | bandpower_lr | 10 | 2236 | 0.652 ± 0.172 | 0.250 | 0.266 | 0.300 | 10/10 | 0.0009766 | [0.552, 0.761] | TRIPWIRE 4-class LOSO > 0.40 — audit before quoting |
| 20260801_000621_bandpower_lr_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTHREF_k0.40 | within-subject-5fold | bandpower_lr | 10 | 2236 | 0.930 ± 0.088 | 0.250 | 0.266 | 0.300 | 10/10 | 0.0009766 | [0.861, 0.974] | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| 20260801_000717_bandpower_lr_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTHREF_k0.40 | LOSO | bandpower_lr | 10 | 2236 | 0.772 ± 0.141 | 0.250 | 0.266 | 0.300 | 10/10 | 0.0009766 | [0.679, 0.853] | TRIPWIRE 4-class LOSO > 0.40 — audit before quoting |
| 20260801_000833_bandpower_lr_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTHREF_k0.80 | within-subject-5fold | bandpower_lr | 10 | 2236 | 0.981 ± 0.032 | 0.250 | 0.266 | 0.300 | 10/10 | 0.0009766 | [0.953, 0.996] | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| 20260801_000900_bandpower_lr_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTHREF_k0.80 | LOSO | bandpower_lr | 10 | 2236 | 0.825 ± 0.146 | 0.250 | 0.266 | 0.300 | 10/10 | 0.0009766 | [0.714, 0.899] | TRIPWIRE 4-class LOSO > 0.40 — audit before quoting |
| 20260801_000919_bandpower_lr_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTHREF_k0.01 | within-subject-5fold | bandpower_lr | 10 | 2236 | 0.268 ± 0.027 | 0.250 | 0.266 | 0.300 | 1/10 | 0.04199 | [0.251, 0.285] | above chance (1/10 subjects, group p=0.042) |
| 20260801_001020_bandpower_lr_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTHREF_k0.01 | LOSO | bandpower_lr | 10 | 2236 | 0.259 ± 0.032 | 0.250 | 0.266 | 0.300 | 1/10 | 0.2734 | [0.242, 0.284] | AT CHANCE |
| 20260801_001107_bandpower_lr_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTHREF_k0.02 | within-subject-5fold | bandpower_lr | 10 | 2236 | 0.276 ± 0.025 | 0.250 | 0.266 | 0.300 | 1/10 | 0.006836 | [0.261, 0.292] | above chance (1/10 subjects, group p=0.00684) |
| 20260801_001203_bandpower_lr_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTHREF_k0.02 | LOSO | bandpower_lr | 10 | 2236 | 0.274 ± 0.034 | 0.250 | 0.266 | 0.300 | 2/10 | 0.03711 | [0.256, 0.299] | above chance (2/10 subjects, group p=0.0371) |
| 20260801_001247_bandpower_lr_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTHREF_k0.03 | within-subject-5fold | bandpower_lr | 10 | 2236 | 0.293 ± 0.028 | 0.250 | 0.266 | 0.300 | 3/10 | 0.001953 | [0.277, 0.311] | above chance (3/10 subjects, group p=0.00195) |
| 20260801_001314_bandpower_lr_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTHREF_k0.03 | LOSO | bandpower_lr | 10 | 2236 | 0.290 ± 0.039 | 0.250 | 0.266 | 0.300 | 3/10 | 0.003906 | [0.269, 0.320] | above chance (3/10 subjects, group p=0.00391) |
| 20260801_011404_eegnet_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTH_k0.40 | within-subject-5fold | eegnet | 10 | 2236 | 0.232 ± 0.021 | 0.250 | 0.266 | 0.300 | 0/10 | 0.9863 | [0.218, 0.244] | AT CHANCE |
| 20260801_014821_eegnet_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTH_k0.20 | within-subject-5fold | eegnet | 10 | 2236 | 0.233 ± 0.027 | 0.250 | 0.266 | 0.300 | 0/10 | 0.9629 | [0.216, 0.249] | AT CHANCE |
| 20260801_022037_eegnet_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTH_k0.10 | within-subject-5fold | eegnet | 10 | 2236 | 0.237 ± 0.027 | 0.250 | 0.266 | 0.300 | 0/10 | 0.9053 | [0.223, 0.256] | AT CHANCE |
| 20260801_025331_eegnet_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTH_k0.05 | within-subject-5fold | eegnet | 10 | 2236 | 0.239 ± 0.025 | 0.250 | 0.266 | 0.300 | 0/10 | 0.8984 | [0.223, 0.254] | AT CHANCE |
| 20260801_032651_eegnet_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTH_k0.40 | LOSO | eegnet | 10 | 2236 | 0.246 ± 0.021 | 0.250 | 0.266 | 0.300 | 0/10 | 0.6875 | [0.232, 0.258] | AT CHANCE |
| 20260801_044112_eegnet_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTH_k0.20 | LOSO | eegnet | 10 | 2236 | 0.253 ± 0.013 | 0.250 | 0.266 | 0.300 | 0/10 | 0.2344 | [0.244, 0.260] | AT CHANCE |
| 20260801_055307_eegnet_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTH_k0.10 | LOSO | eegnet | 10 | 2236 | 0.251 ± 0.013 | 0.250 | 0.266 | 0.300 | 0/10 | 0.3047 | [0.240, 0.258] | AT CHANCE |
| 20260801_070532_eegnet_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTH_k0.05 | LOSO | eegnet | 10 | 2236 | 0.246 ± 0.014 | 0.250 | 0.266 | 0.300 | 0/10 | 0.7422 | [0.237, 0.255] | AT CHANCE |
| 20260802_002528_shallow_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTH_k0.80_shallow | within-subject-5fold | shallow | 10 | 2236 | 0.825 ± 0.259 | 0.250 | 0.266 | 0.300 | 9/10 | 0.0009766 | [0.612, 0.952] | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| 20260802_002649_bandpower_lr_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTHREF_k0.00 | within-subject-5fold | bandpower_lr | 10 | 2236 | 0.266 ± 0.038 | 0.250 | 0.266 | 0.300 | 1/10 | 0.1104 | [0.244, 0.292] | AT CHANCE |
| 20260802_002803_bandpower_lr_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action | within-subject-5fold | bandpower_lr | 10 | 2236 | 0.266 ± 0.038 | 0.250 | 0.266 | 0.300 | 1/10 | 0.1104 | [0.244, 0.292] | AT CHANCE |
| 20260802_002817_bandpower_lr_inner_speech_LOSO | inner_speech | inner | 4class_action | LOSO | bandpower_lr | 10 | 2236 | 0.249 ± 0.025 | 0.250 | 0.266 | 0.300 | 0/10 | 0.5898 | [0.233, 0.264] | AT CHANCE |
| 20260802_002846_bandpower_lr_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action | within-subject-5fold | bandpower_lr | 10 | 2236 | 0.259 ± 0.040 | 0.250 | 0.266 | 0.300 | 2/10 | 0.2695 | [0.237, 0.288] | AT CHANCE |
| 20260802_002905_bandpower_lr_inner_speech_LOSO | inner_speech | inner | 4class_action | LOSO | bandpower_lr | 10 | 2236 | 0.259 ± 0.019 | 0.250 | 0.266 | 0.300 | 0/10 | 0.09473 | [0.247, 0.270] | AT CHANCE |
| 20260802_003003_shallow_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTH_k0.80_shallow | LOSO | shallow | 10 | 2236 | 0.798 ± 0.162 | 0.250 | 0.266 | 0.300 | 10/10 | 0.0009766 | [0.661, 0.876] | TRIPWIRE 4-class LOSO > 0.40 — audit before quoting |
| 20260802_004040_shallow_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTH_k0.00_shallow | within-subject-5fold | shallow | 10 | 2236 | 0.241 ± 0.029 | 0.250 | 0.266 | 0.300 | 0/10 | 0.8418 | [0.224, 0.261] | AT CHANCE |
| 20260802_004518_shallow_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTH_k0.00_shallow | LOSO | shallow | 10 | 2236 | 0.253 ± 0.025 | 0.250 | 0.266 | 0.300 | 1/10 | 0.3223 | [0.237, 0.268] | AT CHANCE |
| 20260802_005413_shallow_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTH_k0.40_shallow | within-subject-5fold | shallow | 10 | 2236 | 0.459 ± 0.164 | 0.250 | 0.266 | 0.300 | 6/10 | 0.0009766 | [0.359, 0.561] | above chance (6/10 subjects, group p=0.000977) |
| 20260802_010013_shallow_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTH_k0.40_shallow | LOSO | shallow | 10 | 2236 | 0.737 ± 0.176 | 0.250 | 0.266 | 0.300 | 10/10 | 0.0009766 | [0.618, 0.837] | TRIPWIRE 4-class LOSO > 0.40 — audit before quoting |
| 20260802_010719_eegnet_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | eegnet | 14 | 3826 | 0.833 ± 0.166 | 0.500 | 0.514 | 0.553 | 13/14 | 0.0007344 | [0.734, 0.909] | above chance (13/14 subjects, group p=0.000734) |
| 20260802_015809_eegnet_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | eegnet | 14 | 3826 | 0.921 ± 0.097 | 0.500 | 0.514 | 0.553 | 14/14 | 0.0004865 | [0.850, 0.960] | above chance (14/14 subjects, group p=0.000487) |
| 20260802_030314_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.651 ± 0.078 | 0.500 | 0.514 | 0.553 | 12/14 | 0.0007369 | [0.612, 0.694] | above chance (12/14 subjects, group p=0.000737) |
| 20260802_030642_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.980 ± 0.031 | 0.500 | 0.514 | 0.553 | 14/14 | 0.0004795 | [0.950, 0.991] | above chance (14/14 subjects, group p=0.00048) |
| 20260802_030707_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.678 ± 0.160 | 0.500 | 0.514 | 0.553 | 8/14 | 0.002865 | [0.597, 0.764] | above chance (8/14 subjects, group p=0.00286) |
| 20260802_030711_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.977 ± 0.045 | 0.500 | 0.514 | 0.553 | 14/14 | 0.0004781 | [0.929, 0.991] | above chance (14/14 subjects, group p=0.000478) |
| 20260802_030714_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.972 ± 0.064 | 0.500 | 0.514 | 0.553 | 14/14 | 0.0003397 | [0.902, 0.990] | above chance (14/14 subjects, group p=0.00034) |
| 20260802_043751_bandpower_lr_karaone_LOSO | karaone | — | karaone_nasal | LOSO | bandpower_lr | 14 | 1392 | 0.504 ± 0.035 | 0.500 | 0.523 | 0.594 | 1/14 | 0.3947 | [0.488, 0.525] | AT CHANCE |
| 20260802_043752_bandpower_lr_karaone_LOSO | karaone | — | karaone_bilabial | LOSO | bandpower_lr | 14 | 1392 | 0.483 ± 0.039 | 0.500 | 0.523 | 0.594 | 0/14 | 0.8809 | [0.457, 0.499] | AT CHANCE |
| 20260802_043752_bandpower_lr_karaone_within-subject-5fold | karaone | — | karaone_nasal | within-subject-5fold | bandpower_lr | 14 | 1392 | 0.584 ± 0.069 | 0.500 | 0.523 | 0.594 | 7/14 | 0.0009387 | [0.551, 0.622] | above chance (7/14 subjects, group p=0.000939) |
| 20260802_043753_bandpower_lr_karaone_LOSO | karaone | — | karaone_iy | LOSO | bandpower_lr | 14 | 1390 | 0.570 ± 0.084 | 0.500 | 0.523 | 0.594 | 4/14 | 0.0011 | [0.536, 0.631] | above chance (4/14 subjects, group p=0.0011) |
| 20260802_043753_bandpower_lr_karaone_within-subject-5fold | karaone | — | karaone_bilabial | within-subject-5fold | bandpower_lr | 14 | 1392 | 0.578 ± 0.070 | 0.500 | 0.523 | 0.594 | 7/14 | 0.002601 | [0.538, 0.611] | above chance (7/14 subjects, group p=0.0026) |
| 20260802_043754_bandpower_lr_karaone_LOSO | karaone | — | karaone_uw | LOSO | bandpower_lr | 14 | 696 | 0.499 ± 0.086 | 0.500 | 0.533 | 0.646 | 1/14 | 0.4875 | [0.455, 0.545] | AT CHANCE |
| 20260802_043754_bandpower_lr_karaone_within-subject-5fold | karaone | — | karaone_iy | within-subject-5fold | bandpower_lr | 14 | 1390 | 0.683 ± 0.088 | 0.500 | 0.523 | 0.594 | 12/14 | 0.0004894 | [0.640, 0.733] | above chance (12/14 subjects, group p=0.000489) |
| 20260802_043755_bandpower_lr_karaone_LOSO | karaone | — | karaone_cv | LOSO | bandpower_lr | 14 | 694 | 0.469 ± 0.060 | 0.500 | 0.533 | 0.646 | 0/14 | 0.9419 | [0.432, 0.496] | AT CHANCE |
| 20260802_043755_bandpower_lr_karaone_within-subject-5fold | karaone | — | karaone_uw | within-subject-5fold | bandpower_lr | 14 | 696 | 0.542 ± 0.122 | 0.500 | 0.533 | 0.646 | 3/14 | 0.1728 | [0.487, 0.618] | mean above pooled threshold but NOT significant at group level |
| 20260802_043756_bandpower_lr_karaone_LOSO | karaone | — | karaone_cv | LOSO | bandpower_lr | 14 | 694 | 0.489 ± 0.053 | 0.500 | 0.533 | 0.646 | 0/14 | 0.8817 | [0.460, 0.515] | AT CHANCE |
| 20260802_043756_bandpower_lr_karaone_within-subject-5fold | karaone | — | karaone_cv | within-subject-5fold | bandpower_lr | 14 | 694 | 0.517 ± 0.103 | 0.500 | 0.533 | 0.646 | 3/14 | 0.3122 | [0.465, 0.571] | AT CHANCE |
| 20260802_043837_bandpower_lr_karaone_LOSO | karaone | — | karaone_nasal | LOSO | bandpower_lr | 14 | 1392 | 0.539 ± 0.057 | 0.500 | 0.523 | 0.594 | 3/14 | 0.014 | [0.511, 0.571] | above chance (3/14 subjects, group p=0.014) |
| 20260802_044054_bandpower_lr_karaone_LOSO | karaone | — | karaone_nasal | LOSO | bandpower_lr | 14 | 1392 | 0.519 ± 0.031 | 0.500 | 0.523 | 0.594 | 1/14 | 0.01841 | [0.504, 0.538] | group test significant (p=0.0184) but mean below pooled threshold |
| 20260802_044054_bandpower_lr_karaone_LOSO__2 | karaone | — | karaone_nasal | LOSO | bandpower_lr | 14 | 1392 | 0.504 ± 0.035 | 0.500 | 0.523 | 0.594 | 1/14 | 0.3947 | [0.488, 0.525] | AT CHANCE |
| 20260802_044055_bandpower_lr_karaone_LOSO | karaone | — | karaone_bilabial | LOSO | bandpower_lr | 14 | 1392 | 0.488 ± 0.050 | 0.500 | 0.523 | 0.594 | 0/14 | 0.7333 | [0.455, 0.509] | AT CHANCE |
| 20260802_044055_bandpower_lr_karaone_LOSO__2 | karaone | — | karaone_bilabial | LOSO | bandpower_lr | 14 | 1392 | 0.483 ± 0.039 | 0.500 | 0.523 | 0.594 | 0/14 | 0.8809 | [0.457, 0.499] | AT CHANCE |
| 20260802_044055_bandpower_lr_karaone_within-subject-5fold | karaone | — | karaone_nasal | within-subject-5fold | bandpower_lr | 14 | 1392 | 0.524 ± 0.062 | 0.500 | 0.523 | 0.594 | 2/14 | 0.1225 | [0.495, 0.561] | mean above pooled threshold but NOT significant at group level |
| 20260802_044055_bandpower_lr_karaone_within-subject-5fold__2 | karaone | — | karaone_nasal | within-subject-5fold | bandpower_lr | 14 | 1392 | 0.584 ± 0.069 | 0.500 | 0.523 | 0.594 | 7/14 | 0.0009387 | [0.551, 0.622] | above chance (7/14 subjects, group p=0.000939) |
| 20260802_044056_bandpower_lr_karaone_LOSO | karaone | — | karaone_iy | LOSO | bandpower_lr | 14 | 1390 | 0.575 ± 0.071 | 0.500 | 0.523 | 0.594 | 5/14 | 0.0004851 | [0.546, 0.625] | above chance (5/14 subjects, group p=0.000485) |
| 20260802_044056_bandpower_lr_karaone_LOSO__2 | karaone | — | karaone_iy | LOSO | bandpower_lr | 14 | 1390 | 0.570 ± 0.084 | 0.500 | 0.523 | 0.594 | 4/14 | 0.0011 | [0.536, 0.631] | above chance (4/14 subjects, group p=0.0011) |
| 20260802_044056_bandpower_lr_karaone_within-subject-5fold | karaone | — | karaone_bilabial | within-subject-5fold | bandpower_lr | 14 | 1392 | 0.546 ± 0.042 | 0.500 | 0.523 | 0.594 | 4/14 | 0.002275 | [0.522, 0.566] | above chance (4/14 subjects, group p=0.00227) |
| 20260802_044056_bandpower_lr_karaone_within-subject-5fold__2 | karaone | — | karaone_bilabial | within-subject-5fold | bandpower_lr | 14 | 1392 | 0.578 ± 0.070 | 0.500 | 0.523 | 0.594 | 7/14 | 0.002601 | [0.538, 0.611] | above chance (7/14 subjects, group p=0.0026) |
| 20260802_044057_bandpower_lr_karaone_LOSO | karaone | — | karaone_uw | LOSO | bandpower_lr | 14 | 696 | 0.524 ± 0.042 | 0.500 | 0.533 | 0.646 | 0/14 | 0.01594 | [0.504, 0.549] | group test significant (p=0.0159) but mean below pooled threshold |
| 20260802_044057_bandpower_lr_karaone_LOSO__2 | karaone | — | karaone_uw | LOSO | bandpower_lr | 14 | 696 | 0.499 ± 0.086 | 0.500 | 0.533 | 0.646 | 1/14 | 0.4875 | [0.455, 0.545] | AT CHANCE |
| 20260802_044057_bandpower_lr_karaone_within-subject-5fold | karaone | — | karaone_iy | within-subject-5fold | bandpower_lr | 14 | 1390 | 0.628 ± 0.088 | 0.500 | 0.523 | 0.594 | 10/14 | 0.0006091 | [0.588, 0.681] | above chance (10/14 subjects, group p=0.000609) |
| 20260802_044057_bandpower_lr_karaone_within-subject-5fold__2 | karaone | — | karaone_iy | within-subject-5fold | bandpower_lr | 14 | 1390 | 0.683 ± 0.088 | 0.500 | 0.523 | 0.594 | 12/14 | 0.0004894 | [0.640, 0.733] | above chance (12/14 subjects, group p=0.000489) |
| 20260802_044057_bandpower_lr_karaone_within-subject-5fold__3 | karaone | — | karaone_uw | within-subject-5fold | bandpower_lr | 14 | 696 | 0.547 ± 0.100 | 0.500 | 0.533 | 0.646 | 2/14 | 0.04276 | [0.494, 0.599] | above chance (2/14 subjects, group p=0.0428) |
| 20260802_044058_bandpower_lr_karaone_LOSO | karaone | — | karaone_cv | LOSO | bandpower_lr | 14 | 694 | 0.469 ± 0.060 | 0.500 | 0.533 | 0.646 | 0/14 | 0.9419 | [0.432, 0.496] | AT CHANCE |
| 20260802_044058_bandpower_lr_karaone_LOSO__2 | karaone | — | karaone_cv | LOSO | bandpower_lr | 14 | 694 | 0.489 ± 0.053 | 0.500 | 0.533 | 0.646 | 0/14 | 0.8817 | [0.460, 0.515] | AT CHANCE |
| 20260802_044058_bandpower_lr_karaone_within-subject-5fold | karaone | — | karaone_uw | within-subject-5fold | bandpower_lr | 14 | 696 | 0.542 ± 0.122 | 0.500 | 0.533 | 0.646 | 3/14 | 0.1728 | [0.487, 0.618] | mean above pooled threshold but NOT significant at group level |
| 20260802_044058_bandpower_lr_karaone_within-subject-5fold__2 | karaone | — | karaone_cv | within-subject-5fold | bandpower_lr | 14 | 694 | 0.514 ± 0.062 | 0.500 | 0.533 | 0.646 | 0/14 | 0.2208 | [0.479, 0.546] | AT CHANCE |
| 20260802_044059_bandpower_lr_karaone_within-subject-5fold | karaone | — | karaone_cv | within-subject-5fold | bandpower_lr | 14 | 694 | 0.517 ± 0.103 | 0.500 | 0.533 | 0.646 | 3/14 | 0.3122 | [0.465, 0.571] | AT CHANCE |
| 20260802_044131_bandpower_lr_karaone_LOSO | karaone | — | karaone_nasal | LOSO | bandpower_lr | 14 | 1392 | 0.506 ± 0.054 | 0.500 | 0.523 | 0.594 | 1/14 | 0.3994 | [0.479, 0.537] | AT CHANCE |
| 20260802_044131_bandpower_lr_karaone_LOSO__2 | karaone | — | karaone_nasal | LOSO | bandpower_lr | 14 | 1392 | 0.539 ± 0.057 | 0.500 | 0.523 | 0.594 | 3/14 | 0.014 | [0.511, 0.571] | above chance (3/14 subjects, group p=0.014) |
| 20260802_044823_bandpower_lr_karaone_LOSO | karaone | — | DIAGNOSTIC_word_vs_phoneme | LOSO | bandpower_lr | 14 | 1392 | 0.563 ± 0.056 | 0.500 | 0.523 | 0.594 | 4/14 | 0.001812 | [0.537, 0.595] | above chance (4/14 subjects, group p=0.00181) |
| 20260802_044824_bandpower_lr_karaone_LOSO | karaone | — | DIAGNOSTIC_word_vs_phoneme | LOSO | bandpower_lr | 14 | 1392 | 0.578 ± 0.076 | 0.500 | 0.523 | 0.594 | 4/14 | 0.001159 | [0.546, 0.626] | above chance (4/14 subjects, group p=0.00116) |
| 20260802_044825_bandpower_lr_karaone_within-subject-5fold | karaone | — | DIAGNOSTIC_word_vs_phoneme | within-subject-5fold | bandpower_lr | 14 | 1392 | 0.740 ± 0.078 | 0.500 | 0.523 | 0.594 | 14/14 | 0.0004823 | [0.697, 0.779] | above chance (14/14 subjects, group p=0.000482) |
| 20260802_044826_bandpower_lr_karaone_within-subject-5fold | karaone | — | DIAGNOSTIC_word_vs_phoneme | within-subject-5fold | bandpower_lr | 14 | 1392 | 0.837 ± 0.068 | 0.500 | 0.523 | 0.594 | 14/14 | 0.0004894 | [0.802, 0.872] | above chance (14/14 subjects, group p=0.000489) |
| 20260802_044951_bandpower_lr_karaone_LOSO | karaone | — | DIAGNOSTIC_iy_phoneme_only | LOSO | bandpower_lr | 14 | 1044 | 0.506 ± 0.036 | 0.500 | 0.527 | 0.611 | 0/14 | 0.4796 | [0.491, 0.531] | AT CHANCE |
| 20260802_044951_bandpower_lr_karaone_LOSO__2 | karaone | — | DIAGNOSTIC_iy_phoneme_only | LOSO | bandpower_lr | 14 | 1044 | 0.515 ± 0.048 | 0.500 | 0.527 | 0.611 | 0/14 | 0.1157 | [0.490, 0.540] | AT CHANCE |
| 20260802_044952_bandpower_lr_karaone_within-subject-5fold | karaone | — | DIAGNOSTIC_iy_phoneme_only | within-subject-5fold | bandpower_lr | 14 | 1044 | 0.552 ± 0.089 | 0.500 | 0.527 | 0.611 | 5/14 | 0.0297 | [0.509, 0.602] | above chance (5/14 subjects, group p=0.0297) |
| 20260802_044952_bandpower_lr_karaone_within-subject-5fold__2 | karaone | — | DIAGNOSTIC_iy_phoneme_only | within-subject-5fold | bandpower_lr | 14 | 1044 | 0.588 ± 0.109 | 0.500 | 0.527 | 0.611 | 7/14 | 0.009593 | [0.527, 0.643] | above chance (7/14 subjects, group p=0.00959) |
| 20260802_055206_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.651 ± 0.078 | 0.500 | 0.514 | 0.553 | 12/14 | 0.0007369 | [0.612, 0.694] | above chance (12/14 subjects, group p=0.000737) |
| 20260802_055207_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.590 ± 0.077 | 0.500 | 0.514 | 0.553 | 9/14 | 0.001286 | [0.551, 0.632] | above chance (9/14 subjects, group p=0.00129) |
| 20260802_055207_bandpower_lr_karaone_route_b_LOSO__2 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.597 ± 0.061 | 0.500 | 0.514 | 0.553 | 11/14 | 0.0004865 | [0.567, 0.631] | above chance (11/14 subjects, group p=0.000487) |
| 20260802_055207_bandpower_lr_karaone_route_b_LOSO__3 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.640 ± 0.089 | 0.500 | 0.514 | 0.553 | 12/14 | 0.0004837 | [0.599, 0.693] | above chance (12/14 subjects, group p=0.000484) |
| 20260802_055208_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.587 ± 0.053 | 0.500 | 0.514 | 0.553 | 11/14 | 0.0006074 | [0.560, 0.614] | above chance (11/14 subjects, group p=0.000607) |
| 20260802_055208_bandpower_lr_karaone_route_b_LOSO__2 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.603 ± 0.082 | 0.500 | 0.514 | 0.553 | 9/14 | 0.0007369 | [0.566, 0.650] | above chance (9/14 subjects, group p=0.000737) |
| 20260802_055208_bandpower_lr_karaone_route_b_LOSO__3 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.572 ± 0.067 | 0.500 | 0.514 | 0.553 | 7/14 | 0.0009338 | [0.540, 0.609] | above chance (7/14 subjects, group p=0.000934) |
| 20260802_055237_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.628 ± 0.073 | 0.500 | 0.514 | 0.553 | 11/14 | 6.104e-05 | [0.591, 0.668] | above chance (11/14 subjects, group p=6.1e-05) |
| 20260802_055237_bandpower_lr_karaone_route_b_LOSO__2 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.639 ± 0.077 | 0.500 | 0.514 | 0.553 | 11/14 | 0.0004894 | [0.599, 0.680] | above chance (11/14 subjects, group p=0.000489) |
| 20260802_055238_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.595 ± 0.057 | 0.500 | 0.514 | 0.553 | 10/14 | 0.0004894 | [0.568, 0.629] | above chance (10/14 subjects, group p=0.000489) |
| 20260802_055238_bandpower_lr_karaone_route_b_LOSO__2 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.641 ± 0.088 | 0.500 | 0.514 | 0.553 | 12/14 | 0.0004894 | [0.600, 0.694] | above chance (12/14 subjects, group p=0.000489) |
| 20260802_055239_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.590 ± 0.052 | 0.500 | 0.514 | 0.553 | 11/14 | 0.0006108 | [0.562, 0.617] | above chance (11/14 subjects, group p=0.000611) |
| 20260802_055239_bandpower_lr_karaone_route_b_LOSO__2 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.601 ± 0.080 | 0.500 | 0.514 | 0.553 | 9/14 | 0.0007369 | [0.564, 0.647] | above chance (9/14 subjects, group p=0.000737) |
| 20260802_055239_bandpower_lr_karaone_route_b_LOSO__3 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.575 ± 0.065 | 0.500 | 0.514 | 0.553 | 7/14 | 0.0006091 | [0.545, 0.612] | above chance (7/14 subjects, group p=0.000609) |
| 20260802_055540_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.651 ± 0.078 | 0.500 | 0.514 | 0.553 | 12/14 | 0.0007369 | [0.612, 0.694] | above chance (12/14 subjects, group p=0.000737) |
| 20260802_055541_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.590 ± 0.077 | 0.500 | 0.514 | 0.553 | 9/14 | 0.001286 | [0.551, 0.632] | above chance (9/14 subjects, group p=0.00129) |
| 20260802_055541_bandpower_lr_karaone_route_b_LOSO__2 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.597 ± 0.061 | 0.500 | 0.514 | 0.553 | 11/14 | 0.0004865 | [0.567, 0.631] | above chance (11/14 subjects, group p=0.000487) |
| 20260802_055541_bandpower_lr_karaone_route_b_LOSO__3 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.640 ± 0.089 | 0.500 | 0.514 | 0.553 | 12/14 | 0.0004837 | [0.599, 0.693] | above chance (12/14 subjects, group p=0.000484) |
| 20260802_055542_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.587 ± 0.053 | 0.500 | 0.514 | 0.553 | 11/14 | 0.0006074 | [0.560, 0.614] | above chance (11/14 subjects, group p=0.000607) |
| 20260802_055542_bandpower_lr_karaone_route_b_LOSO__2 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.603 ± 0.082 | 0.500 | 0.514 | 0.553 | 9/14 | 0.0007369 | [0.566, 0.650] | above chance (9/14 subjects, group p=0.000737) |
| 20260802_055542_bandpower_lr_karaone_route_b_LOSO__3 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.572 ± 0.067 | 0.500 | 0.514 | 0.553 | 7/14 | 0.0009338 | [0.540, 0.609] | above chance (7/14 subjects, group p=0.000934) |
| 20260802_055610_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.628 ± 0.073 | 0.500 | 0.514 | 0.553 | 11/14 | 6.104e-05 | [0.591, 0.668] | above chance (11/14 subjects, group p=6.1e-05) |
| 20260802_055611_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.639 ± 0.077 | 0.500 | 0.514 | 0.553 | 11/14 | 0.0004894 | [0.599, 0.680] | above chance (11/14 subjects, group p=0.000489) |
| 20260802_055611_bandpower_lr_karaone_route_b_LOSO__2 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.595 ± 0.057 | 0.500 | 0.514 | 0.553 | 10/14 | 0.0004894 | [0.568, 0.629] | above chance (10/14 subjects, group p=0.000489) |
| 20260802_055612_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.641 ± 0.088 | 0.500 | 0.514 | 0.553 | 12/14 | 0.0004894 | [0.600, 0.694] | above chance (12/14 subjects, group p=0.000489) |
| 20260802_055612_bandpower_lr_karaone_route_b_LOSO__2 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.590 ± 0.052 | 0.500 | 0.514 | 0.553 | 11/14 | 0.0006108 | [0.562, 0.617] | above chance (11/14 subjects, group p=0.000611) |
| 20260802_055612_bandpower_lr_karaone_route_b_LOSO__3 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.601 ± 0.080 | 0.500 | 0.514 | 0.553 | 9/14 | 0.0007369 | [0.564, 0.647] | above chance (9/14 subjects, group p=0.000737) |
| 20260802_055612_bandpower_lr_karaone_route_b_LOSO__4 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.575 ± 0.065 | 0.500 | 0.514 | 0.553 | 7/14 | 0.0006091 | [0.545, 0.612] | above chance (7/14 subjects, group p=0.000609) |
| 20260802_055812_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.567 ± 0.045 | 0.500 | 0.527 | 0.553 | 3/4 | 0.0625 | [0.525, 0.613] | mean above pooled threshold but NOT significant at group level |
| 20260802_055813_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.513 ± 0.027 | 0.500 | 0.527 | 0.553 | 1/4 | 0.3125 | [0.491, 0.546] | AT CHANCE |
| 20260802_055814_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.630 ± 0.063 | 0.500 | 0.527 | 0.553 | 3/4 | 0.0625 | [0.554, 0.678] | mean above pooled threshold but NOT significant at group level |
| 20260802_055816_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.591 ± 0.067 | 0.500 | 0.527 | 0.553 | 3/4 | 0.0625 | [0.534, 0.670] | mean above pooled threshold but NOT significant at group level |
| 20260802_055816_bandpower_lr_karaone_route_b_LOSO__2 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.511 ± 0.054 | 0.500 | 0.527 | 0.553 | 1/4 | 0.5625 | [0.459, 0.562] | AT CHANCE |
| 20260802_055911_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.567 ± 0.045 | 0.500 | 0.527 | 0.553 | 3/4 | 0.0625 | [0.525, 0.613] | mean above pooled threshold but NOT significant at group level |
| 20260802_055912_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.513 ± 0.027 | 0.500 | 0.527 | 0.553 | 1/4 | 0.3125 | [0.491, 0.546] | AT CHANCE |
| 20260802_055913_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.630 ± 0.063 | 0.500 | 0.527 | 0.553 | 3/4 | 0.0625 | [0.554, 0.678] | mean above pooled threshold but NOT significant at group level |
| 20260802_055914_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.591 ± 0.067 | 0.500 | 0.527 | 0.553 | 3/4 | 0.0625 | [0.534, 0.670] | mean above pooled threshold but NOT significant at group level |
| 20260802_055915_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.511 ± 0.054 | 0.500 | 0.527 | 0.553 | 1/4 | 0.5625 | [0.459, 0.562] | AT CHANCE |
| 20260802_055916_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.575 ± 0.041 | 0.500 | 0.527 | 0.553 | 3/4 | 0.0625 | [0.504, 0.599] | mean above pooled threshold but NOT significant at group level |
| 20260802_055917_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.527 ± 0.059 | 0.500 | 0.527 | 0.553 | 1/4 | 0.3125 | [0.475, 0.595] | mean above pooled threshold but NOT significant at group level |
| 20260802_060017_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.567 ± 0.045 | 0.500 | 0.527 | 0.553 | 3/4 | 0.0625 | [0.525, 0.613] | mean above pooled threshold but NOT significant at group level |
| 20260802_060017_bandpower_lr_karaone_route_b_LOSO__2 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.517 ± 0.029 | 0.500 | 0.527 | 0.553 | 1/4 | 0.3125 | [0.494, 0.552] | AT CHANCE |
| 20260802_060017_bandpower_lr_karaone_route_b_LOSO__3 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.563 ± 0.049 | 0.500 | 0.527 | 0.553 | 3/4 | 0.125 | [0.509, 0.597] | mean above pooled threshold but NOT significant at group level |
| 20260802_060017_bandpower_lr_karaone_route_b_LOSO__4 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.527 ± 0.021 | 0.500 | 0.527 | 0.553 | 1/4 | 0.0625 | [0.509, 0.553] | mean above pooled threshold but NOT significant at group level |
| 20260802_060017_bandpower_lr_karaone_route_b_LOSO__5 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.546 ± 0.107 | 0.500 | 0.527 | 0.553 | 2/4 | 0.3125 | [0.428, 0.634] | mean above pooled threshold but NOT significant at group level |
| 20260802_060017_bandpower_lr_karaone_route_b_LOSO__6 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.563 ± 0.089 | 0.500 | 0.527 | 0.553 | 2/4 | 0.25 | [0.494, 0.672] | mean above pooled threshold but NOT significant at group level |
| 20260802_060018_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.490 ± 0.059 | 0.500 | 0.527 | 0.553 | 0/4 | 0.4375 | [0.390, 0.527] | AT CHANCE |
| 20260802_060019_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.513 ± 0.027 | 0.500 | 0.527 | 0.553 | 1/4 | 0.3125 | [0.491, 0.546] | AT CHANCE |
| 20260802_060020_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.630 ± 0.063 | 0.500 | 0.527 | 0.553 | 3/4 | 0.0625 | [0.554, 0.678] | mean above pooled threshold but NOT significant at group level |
| 20260802_060020_bandpower_lr_karaone_route_b_LOSO__2 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.637 ± 0.077 | 0.500 | 0.527 | 0.553 | 3/4 | 0.0625 | [0.550, 0.697] | mean above pooled threshold but NOT significant at group level |
| 20260802_060020_bandpower_lr_karaone_route_b_LOSO__3 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.598 ± 0.034 | 0.500 | 0.527 | 0.553 | 3/4 | 0.0625 | [0.558, 0.624] | mean above pooled threshold but NOT significant at group level |
| 20260802_060020_bandpower_lr_karaone_route_b_LOSO__4 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.619 ± 0.034 | 0.500 | 0.527 | 0.553 | 4/4 | 0.0625 | [0.561, 0.639] | mean above pooled threshold but NOT significant at group level |
| 20260802_060020_bandpower_lr_karaone_route_b_LOSO__5 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.601 ± 0.080 | 0.500 | 0.527 | 0.553 | 2/4 | 0.0625 | [0.545, 0.698] | mean above pooled threshold but NOT significant at group level |
| 20260802_060020_bandpower_lr_karaone_route_b_LOSO__6 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.598 ± 0.077 | 0.500 | 0.527 | 0.553 | 3/4 | 0.0625 | [0.530, 0.671] | mean above pooled threshold but NOT significant at group level |
| 20260802_060020_bandpower_lr_karaone_route_b_LOSO__7 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.550 ± 0.039 | 0.500 | 0.527 | 0.553 | 2/4 | 0.0625 | [0.517, 0.597] | mean above pooled threshold but NOT significant at group level |
| 20260802_060021_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.591 ± 0.067 | 0.500 | 0.527 | 0.553 | 3/4 | 0.0625 | [0.534, 0.670] | mean above pooled threshold but NOT significant at group level |
| 20260802_060022_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.511 ± 0.054 | 0.500 | 0.527 | 0.553 | 1/4 | 0.5625 | [0.459, 0.562] | AT CHANCE |
| 20260802_060023_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.575 ± 0.041 | 0.500 | 0.527 | 0.553 | 3/4 | 0.0625 | [0.504, 0.599] | mean above pooled threshold but NOT significant at group level |
| 20260802_060023_bandpower_lr_karaone_route_b_LOSO__2 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.580 ± 0.041 | 0.500 | 0.527 | 0.553 | 2/4 | 0.0625 | [0.537, 0.619] | mean above pooled threshold but NOT significant at group level |
| 20260802_060023_bandpower_lr_karaone_route_b_LOSO__3 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.531 ± 0.041 | 0.500 | 0.527 | 0.553 | 1/4 | 0.125 | [0.496, 0.579] | mean above pooled threshold but NOT significant at group level |
| 20260802_060023_bandpower_lr_karaone_route_b_LOSO__4 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.553 ± 0.044 | 0.500 | 0.527 | 0.553 | 2/4 | 0.125 | [0.504, 0.591] | mean above pooled threshold but NOT significant at group level |
| 20260802_060023_bandpower_lr_karaone_route_b_LOSO__5 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.531 ± 0.016 | 0.500 | 0.527 | 0.553 | 0/4 | 0.0625 | [0.504, 0.542] | mean above pooled threshold but NOT significant at group level |
| 20260802_060023_bandpower_lr_karaone_route_b_LOSO__6 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.530 ± 0.019 | 0.500 | 0.527 | 0.553 | 1/4 | 0.0625 | [0.509, 0.547] | mean above pooled threshold but NOT significant at group level |
| 20260802_060024_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.579 ± 0.065 | 0.500 | 0.527 | 0.553 | 3/4 | 0.125 | [0.502, 0.634] | mean above pooled threshold but NOT significant at group level |
| 20260802_060025_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.527 ± 0.059 | 0.500 | 0.527 | 0.553 | 1/4 | 0.3125 | [0.475, 0.595] | mean above pooled threshold but NOT significant at group level |
| 20260802_060327_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 4 | 1056 | 0.567 ± 0.045 | 0.500 | 0.527 | 0.553 | 3/4 | 0.0625 | [0.525, 0.613] | mean above pooled threshold but NOT significant at group level |
| 20260802_105029_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.651 ± 0.078 | 0.500 | 0.514 | 0.553 | 12/14 | 0.0007369 | [0.612, 0.694] | above chance (12/14 subjects, group p=0.000737) |
| 20260802_105117_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.651 ± 0.078 | 0.500 | 0.514 | 0.553 | 12/14 | 0.0007369 | [0.612, 0.694] | above chance (12/14 subjects, group p=0.000737) |
| 20260802_105118_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.590 ± 0.077 | 0.500 | 0.514 | 0.553 | 9/14 | 0.001286 | [0.551, 0.632] | above chance (9/14 subjects, group p=0.00129) |
| 20260802_105118_bandpower_lr_karaone_route_b_LOSO__2 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.597 ± 0.061 | 0.500 | 0.514 | 0.553 | 11/14 | 0.0004865 | [0.567, 0.631] | above chance (11/14 subjects, group p=0.000487) |
| 20260802_105119_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.640 ± 0.089 | 0.500 | 0.514 | 0.553 | 12/14 | 0.0004837 | [0.599, 0.693] | above chance (12/14 subjects, group p=0.000484) |
| 20260802_105119_bandpower_lr_karaone_route_b_LOSO__2 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.587 ± 0.053 | 0.500 | 0.514 | 0.553 | 11/14 | 0.0006074 | [0.560, 0.614] | above chance (11/14 subjects, group p=0.000607) |
| 20260802_105119_bandpower_lr_karaone_route_b_LOSO__3 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.603 ± 0.082 | 0.500 | 0.514 | 0.553 | 9/14 | 0.0007369 | [0.566, 0.650] | above chance (9/14 subjects, group p=0.000737) |
| 20260802_105120_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.572 ± 0.067 | 0.500 | 0.514 | 0.553 | 7/14 | 0.0009338 | [0.540, 0.609] | above chance (7/14 subjects, group p=0.000934) |
| 20260802_105132_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.647 ± 0.084 | 0.500 | 0.514 | 0.553 | 12/14 | 6.104e-05 | [0.605, 0.693] | above chance (12/14 subjects, group p=6.1e-05) |
| 20260802_105139_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.697 ± 0.075 | 0.500 | 0.514 | 0.553 | 14/14 | 0.0004879 | [0.655, 0.732] | above chance (14/14 subjects, group p=0.000488) |
| 20260802_105140_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.668 ± 0.079 | 0.500 | 0.514 | 0.553 | 12/14 | 6.104e-05 | [0.626, 0.709] | above chance (12/14 subjects, group p=6.1e-05) |
| 20260802_105140_bandpower_lr_karaone_route_b_LOSO__2 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.642 ± 0.055 | 0.500 | 0.514 | 0.553 | 13/14 | 0.0004894 | [0.614, 0.672] | above chance (13/14 subjects, group p=0.000489) |
| 20260802_105140_bandpower_lr_karaone_route_b_LOSO__3 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.648 ± 0.061 | 0.500 | 0.514 | 0.553 | 14/14 | 6.104e-05 | [0.619, 0.683] | above chance (14/14 subjects, group p=6.1e-05) |
| 20260802_105141_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.641 ± 0.056 | 0.500 | 0.514 | 0.553 | 13/14 | 0.0004894 | [0.611, 0.669] | above chance (13/14 subjects, group p=0.000489) |
| 20260802_105141_bandpower_lr_karaone_route_b_LOSO__2 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.625 ± 0.083 | 0.500 | 0.514 | 0.553 | 10/14 | 0.0007344 | [0.583, 0.669] | above chance (10/14 subjects, group p=0.000734) |
| 20260802_105141_bandpower_lr_karaone_route_b_LOSO__3 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.637 ± 0.076 | 0.500 | 0.514 | 0.553 | 13/14 | 0.0004865 | [0.601, 0.680] | above chance (13/14 subjects, group p=0.000487) |
| 20260802_105148_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.597 ± 0.047 | 0.500 | 0.514 | 0.553 | 12/14 | 0.0004879 | [0.575, 0.624] | above chance (12/14 subjects, group p=0.000488) |
| 20260802_105156_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.610 ± 0.059 | 0.500 | 0.514 | 0.553 | 11/14 | 6.104e-05 | [0.579, 0.642] | above chance (11/14 subjects, group p=6.1e-05) |
| 20260802_105157_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.537 ± 0.052 | 0.500 | 0.514 | 0.553 | 6/14 | 0.009269 | [0.513, 0.568] | above chance (6/14 subjects, group p=0.00927) |
| 20260802_105157_bandpower_lr_karaone_route_b_LOSO__2 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.559 ± 0.054 | 0.500 | 0.514 | 0.553 | 8/14 | 0.002601 | [0.531, 0.587] | above chance (8/14 subjects, group p=0.0026) |
| 20260802_105158_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.599 ± 0.073 | 0.500 | 0.514 | 0.553 | 8/14 | 6.104e-05 | [0.562, 0.639] | above chance (8/14 subjects, group p=6.1e-05) |
| 20260802_105158_bandpower_lr_karaone_route_b_LOSO__2 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.537 ± 0.053 | 0.500 | 0.514 | 0.553 | 5/14 | 0.01506 | [0.510, 0.565] | above chance (5/14 subjects, group p=0.0151) |
| 20260802_105158_bandpower_lr_karaone_route_b_LOSO__3 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.548 ± 0.039 | 0.500 | 0.514 | 0.553 | 4/14 | 0.0006108 | [0.531, 0.573] | above chance (4/14 subjects, group p=0.000611) |
| 20260802_105159_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.521 ± 0.038 | 0.500 | 0.514 | 0.553 | 2/14 | 0.03559 | [0.502, 0.541] | above chance (2/14 subjects, group p=0.0356) |
| 20260802_105208_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.610 ± 0.058 | 0.500 | 0.514 | 0.553 | 13/14 | 0.0004879 | [0.584, 0.646] | above chance (13/14 subjects, group p=0.000488) |
| 20260802_105209_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.609 ± 0.071 | 0.500 | 0.514 | 0.553 | 10/14 | 0.0001221 | [0.573, 0.646] | above chance (10/14 subjects, group p=0.000122) |
| 20260802_105209_bandpower_lr_karaone_route_b_LOSO__2 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.560 ± 0.057 | 0.500 | 0.514 | 0.553 | 8/14 | 0.001526 | [0.528, 0.588] | above chance (8/14 subjects, group p=0.00153) |
| 20260802_105209_bandpower_lr_karaone_route_b_LOSO__3 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.565 ± 0.039 | 0.500 | 0.514 | 0.553 | 9/14 | 0.0004894 | [0.545, 0.587] | above chance (9/14 subjects, group p=0.000489) |
| 20260802_105210_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.556 ± 0.035 | 0.500 | 0.514 | 0.553 | 6/14 | 0.0004894 | [0.540, 0.577] | above chance (6/14 subjects, group p=0.000489) |
| 20260802_105210_bandpower_lr_karaone_route_b_LOSO__2 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.556 ± 0.062 | 0.500 | 0.514 | 0.553 | 6/14 | 0.001859 | [0.529, 0.595] | above chance (6/14 subjects, group p=0.00186) |
| 20260802_105210_bandpower_lr_karaone_route_b_LOSO__3 | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.572 ± 0.042 | 0.500 | 0.514 | 0.553 | 9/14 | 0.0006796 | [0.548, 0.592] | above chance (9/14 subjects, group p=0.00068) |
| 20260802_105217_bandpower_lr_karaone_route_b_LOSO | karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 14 | 3826 | 0.562 ± 0.062 | 0.500 | 0.514 | 0.553 | 5/14 | 0.0007596 | [0.537, 0.605] | above chance (5/14 subjects, group p=0.00076) |
| 20260810_121027_eegnet_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTH_k0.00_r1_logpow | within-subject-5fold | eegnet | 10 | 2236 | 0.244 ± 0.023 | 0.250 | 0.266 | 0.300 | 0/10 | 0.8779 | [0.233, 0.264] | AT CHANCE |
| 20260810_125047_eegnet_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTH_k0.80_r1_logpow | within-subject-5fold | eegnet | 10 | 2236 | 0.264 ± 0.039 | 0.250 | 0.266 | 0.300 | 2/10 | 0.2734 | [0.244, 0.291] | AT CHANCE |
| 20260810_133524_eegnet_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTH_k0.40_r1_logpow | within-subject-5fold | eegnet | 10 | 2236 | 0.250 ± 0.027 | 0.250 | 0.266 | 0.300 | 1/10 | 0.6328 | [0.236, 0.271] | AT CHANCE |
| 20260810_143747_eegnet_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTH_k0.10_r1_logpow | within-subject-5fold | eegnet | 10 | 2236 | 0.247 ± 0.012 | 0.250 | 0.266 | 0.300 | 0/10 | 0.7656 | [0.240, 0.255] | AT CHANCE |
| 20260810_152004_eegnet_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTH_k0.00_r1_logpow | LOSO | eegnet | 10 | 2236 | 0.252 ± 0.020 | 0.250 | 0.266 | 0.300 | 0/10 | 0.4609 | [0.240, 0.265] | AT CHANCE |
| 20260810_163937_eegnet_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTH_k0.80_r1_logpow | LOSO | eegnet | 10 | 2236 | 0.253 ± 0.022 | 0.250 | 0.266 | 0.300 | 0/10 | 0.3945 | [0.239, 0.267] | AT CHANCE |
| 20260810_182654_eegnet_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTH_k0.40_r1_logpow | LOSO | eegnet | 10 | 2236 | 0.253 ± 0.016 | 0.250 | 0.266 | 0.300 | 0/10 | 0.3965 | [0.244, 0.264] | AT CHANCE |
| 20260810_200136_eegnet_inner_speech_LOSO | inner_speech | inner | 4class_action_SYNTH_k0.10_r1_logpow | LOSO | eegnet | 10 | 2236 | 0.246 ± 0.020 | 0.250 | 0.266 | 0.300 | 0/10 | 0.752 | [0.234, 0.258] | AT CHANCE |
| 20260818_145939_eegnet_inner_speech_LOSO | inner_speech | pronounced | 4class_action | LOSO | eegnet | 10 | 1128 | 0.249 ± 0.058 | 0.250 | 0.272 | 0.325 | 2/10 | 0.6426 | [0.221, 0.294] | AT CHANCE |
| 20260818_151555_eegnet_inner_speech_LOSO | inner_speech | pronounced | 4class_action | LOSO | eegnet | 10 | 1128 | 0.249 ± 0.058 | 0.250 | 0.272 | 0.325 | 2/10 | 0.6426 | [0.221, 0.294] | AT CHANCE |
| 20260818_162813_eegnet_inner_speech_LOSO | inner_speech | pronounced | 4class_action | LOSO | eegnet | 10 | 1128 | 0.251 ± 0.057 | 0.250 | 0.272 | 0.325 | 2/10 | 0.6436 | [0.223, 0.295] | AT CHANCE |
| 20260818_180201_eegnet_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTH_k0.80_r1_multiband | within-subject-5fold | eegnet | 10 | 2236 | 0.919 ± 0.052 | 0.250 | 0.266 | 0.300 | 10/10 | 0.0009766 | [0.883, 0.947] | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| 20260818_192041_eegnet_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action_SYNTH_k0.40_r1_multiband | within-subject-5fold | eegnet | 10 | 2236 | 0.710 ± 0.152 | 0.250 | 0.266 | 0.300 | 10/10 | 0.0009766 | [0.608, 0.797] | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| 20260818_230951_eegnet_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action | within-subject-5fold | eegnet | 10 | 2164 | 0.260 ± 0.031 | 0.250 | 0.266 | 0.303 | 0/10 | 0.1377 | [0.237, 0.277] | AT CHANCE |
| 20260818_232753_eegnet_inner_speech_LOSO | inner_speech | inner | 4class_action | LOSO | eegnet | 10 | 2164 | 0.242 ± 0.028 | 0.250 | 0.266 | 0.303 | 0/10 | 0.8389 | [0.226, 0.261] | AT CHANCE |
| 20260819_001225_eegnet_inner_speech_within-subject-5fold | inner_speech | inner | 4class_action | within-subject-5fold | eegnet | 10 | 2236 | 0.243 ± 0.026 | 0.250 | 0.266 | 0.300 | 0/10 | 0.7266 | [0.227, 0.259] | AT CHANCE |
| 20260819_003312_eegnet_inner_speech_LOSO | inner_speech | inner | 4class_action | LOSO | eegnet | 10 | 2236 | 0.244 ± 0.035 | 0.250 | 0.266 | 0.300 | 1/10 | 0.7217 | [0.222, 0.266] | AT CHANCE |
| 20260819_050129_eegnet_karaone_within-subject-5fold | karaone | — | 4class_action | within-subject-5fold | eegnet | 14 | 696 | 0.267 ± 0.071 | 0.250 | 0.279 | 0.375 | 2/14 | 0.2998 | [0.234, 0.308] | AT CHANCE |
| 20260819_050528_eegnet_karaone_within-subject-5fold | karaone | — | 11class_action | within-subject-5fold | eegnet | 13 | 1781 | 0.145 ± 0.059 | 0.091 | 0.103 | 0.144 | 5/13 | 0.0009766 | [0.118, 0.183] | above chance (5/13 subjects, group p=0.000977) |
| 20260819_051103_eegnet_karaone_LOSO | karaone | — | 11class_action | LOSO | eegnet | 13 | 1781 | 0.093 ± 0.030 | 0.091 | 0.103 | 0.144 | 2/13 | 0.4788 | [0.078, 0.111] | AT CHANCE |
| 20260819_052650_eegnet_karaone_within-subject-5fold | karaone | — | 11class_action | within-subject-5fold | eegnet | 14 | 1913 | 0.115 ± 0.044 | 0.091 | 0.102 | 0.144 | 4/14 | 0.04496 | [0.096, 0.142] | above chance (4/14 subjects, group p=0.045) |
| 20260819_053918_eegnet_karaone_LOSO | karaone | — | 11class_action | LOSO | eegnet | 14 | 1913 | 0.097 ± 0.024 | 0.091 | 0.102 | 0.144 | 1/14 | 0.222 | [0.085, 0.110] | AT CHANCE |
| 20260819_080222_eegnet_karaone_within-subject-5fold | karaone | — | 11class_action | within-subject-5fold | eegnet | 13 | 1781 | 0.163 ± 0.064 | 0.091 | 0.103 | 0.144 | 6/13 | 0.0002441 | [0.134, 0.206] | above chance (6/13 subjects, group p=0.000244) |
| 20260819_081011_eegnet_karaone_within-subject-5fold | karaone | — | 7class_action | within-subject-5fold | eegnet | 13 | 1133 | 0.171 ± 0.048 | 0.143 | 0.161 | 0.214 | 4/13 | 0.03992 | [0.144, 0.196] | above chance (4/13 subjects, group p=0.0399) |
| 20260819_081450_eegnet_karaone_within-subject-5fold | karaone | — | 11class_action | within-subject-5fold | eegnet | 14 | 1913 | 0.120 ± 0.027 | 0.091 | 0.102 | 0.144 | 3/14 | 0.001147 | [0.108, 0.137] | above chance (3/14 subjects, group p=0.00115) |
| 20260819_083257_eegnet_karaone_within-subject-5fold | karaone | — | 7class_action | within-subject-5fold | eegnet | 14 | 1217 | 0.141 ± 0.032 | 0.143 | 0.160 | 0.214 | 0/14 | 0.514 | [0.124, 0.158] | AT CHANCE |
| 20260819_084343_eegnet_karaone_LOSO | karaone | — | 7class_action | LOSO | eegnet | 13 | 1133 | 0.154 ± 0.031 | 0.143 | 0.161 | 0.214 | 1/13 | 0.0957 | [0.140, 0.174] | AT CHANCE |
| 20260819_085742_eegnet_karaone_LOSO | karaone | — | 11class_action | LOSO | eegnet | 13 | 1781 | 0.115 ± 0.023 | 0.091 | 0.103 | 0.144 | 3/13 | 0.0009766 | [0.104, 0.129] | above chance (3/13 subjects, group p=0.000977) |

## Shuffle-label controls

A shuffle control is judged by whether the NULL IT BELONGS TO is centred on chance, not by whether one draw cleared a threshold: under a clean pipeline about 5% of shuffle runs exceed the α=0.05 threshold by construction. A single draw above the line is expected, not evidence of leakage. S0 step 5 replaces these single draws with a 200-run empirical null.

| run_id | acc | chance | sig_thr(pooled) | reading |
|---|---|---|---|---|
| 20260721_111305_eegnet_inner_speech_LOSO | 0.2803 | 0.25 | 0.2722 | one draw above the α=0.05 line — expected ~5% of the time; needs the S0 200-run null to interpret |
| 20260728_152259_eegnet_karaone_route_b_LOSO | 0.4905 | 0.50 | 0.5136 | at chance, as required |

## Leakage tripwires

These are AUDIT TRIGGERS, not disproofs. Run `python scripts/verify_breakthrough.py --run_id <id>` (S2B) before quoting any of these numbers.

| run_id | acc | tripwire |
|---|---|---|
| 20260731_130042_eegnet_inner_speech_within-subject-5fold | 0.6665 | TRIPWIRE within-subject 4-class > 0.55 |
| 20260731_134948_eegnet_inner_speech_within-subject-5fold | 0.6007 | TRIPWIRE within-subject 4-class > 0.55 |
| 20260731_135052_eegnet_inner_speech_within-subject-5fold | 0.5544 | TRIPWIRE within-subject 4-class > 0.55 |
| 20260731_135144_eegnet_inner_speech_within-subject-5fold | 0.5535 | TRIPWIRE within-subject 4-class > 0.55 |
| 20260731_135236_eegnet_inner_speech_within-subject-5fold | 0.6708 | TRIPWIRE within-subject 4-class > 0.55 |
| 20260801_000443_bandpower_lr_inner_speech_within-subject-5fold | 0.5548 | TRIPWIRE within-subject 4-class > 0.55 |
| 20260801_000503_bandpower_lr_inner_speech_LOSO | 0.4564 | TRIPWIRE 4-class LOSO > 0.40 |
| 20260801_000525_bandpower_lr_inner_speech_within-subject-5fold | 0.7884 | TRIPWIRE within-subject 4-class > 0.55 |
| 20260801_000557_bandpower_lr_inner_speech_LOSO | 0.6524 | TRIPWIRE 4-class LOSO > 0.40 |
| 20260801_000621_bandpower_lr_inner_speech_within-subject-5fold | 0.9304 | TRIPWIRE within-subject 4-class > 0.55 |
| 20260801_000717_bandpower_lr_inner_speech_LOSO | 0.7715 | TRIPWIRE 4-class LOSO > 0.40 |
| 20260801_000833_bandpower_lr_inner_speech_within-subject-5fold | 0.9807 | TRIPWIRE within-subject 4-class > 0.55 |
| 20260801_000900_bandpower_lr_inner_speech_LOSO | 0.8251 | TRIPWIRE 4-class LOSO > 0.40 |
| 20260802_002528_shallow_inner_speech_within-subject-5fold | 0.8254 | TRIPWIRE within-subject 4-class > 0.55 |
| 20260802_003003_shallow_inner_speech_LOSO | 0.7979 | TRIPWIRE 4-class LOSO > 0.40 |
| 20260802_010013_shallow_inner_speech_LOSO | 0.7370 | TRIPWIRE 4-class LOSO > 0.40 |
| 20260818_180201_eegnet_inner_speech_within-subject-5fold | 0.9193 | TRIPWIRE within-subject 4-class > 0.55 |
| 20260818_192041_eegnet_inner_speech_within-subject-5fold | 0.7105 | TRIPWIRE within-subject 4-class > 0.55 |

## Best run per (dataset, condition, task, protocol)

| dataset | condition | task | protocol | model | acc | sig_thr(pooled) | Wilcoxon p | verdict |
|---|---|---|---|---|---|---|---|---|
| inner_speech | inner | 4class_action | LOSO | bandpower_lr | 0.2590 | 0.2657 | 0.09473 | AT CHANCE |
| inner_speech | inner | 4class_action | within-subject-5fold | bandpower_lr | 0.2655 | 0.2657 | 0.1104 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTHREF_k0.00 | LOSO | bandpower_lr | 0.2488 | 0.2657 | 0.5898 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTHREF_k0.00 | within-subject-5fold | bandpower_lr | 0.2655 | 0.2657 | 0.1104 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTHREF_k0.01 | LOSO | bandpower_lr | 0.2592 | 0.2657 | 0.2734 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTHREF_k0.01 | within-subject-5fold | bandpower_lr | 0.2679 | 0.2657 | 0.04199 | above chance (1/10 subjects, group p=0.042) |
| inner_speech | inner | 4class_action_SYNTHREF_k0.02 | LOSO | bandpower_lr | 0.2736 | 0.2657 | 0.03711 | above chance (2/10 subjects, group p=0.0371) |
| inner_speech | inner | 4class_action_SYNTHREF_k0.02 | within-subject-5fold | bandpower_lr | 0.2761 | 0.2657 | 0.006836 | above chance (1/10 subjects, group p=0.00684) |
| inner_speech | inner | 4class_action_SYNTHREF_k0.03 | LOSO | bandpower_lr | 0.2901 | 0.2657 | 0.003906 | above chance (3/10 subjects, group p=0.00391) |
| inner_speech | inner | 4class_action_SYNTHREF_k0.03 | within-subject-5fold | bandpower_lr | 0.2927 | 0.2657 | 0.001953 | above chance (3/10 subjects, group p=0.00195) |
| inner_speech | inner | 4class_action_SYNTHREF_k0.05 | LOSO | bandpower_lr | 0.3282 | 0.2657 | 0.001953 | above chance (7/10 subjects, group p=0.00195) |
| inner_speech | inner | 4class_action_SYNTHREF_k0.05 | within-subject-5fold | bandpower_lr | 0.3617 | 0.2657 | 0.0009766 | above chance (7/10 subjects, group p=0.000977) |
| inner_speech | inner | 4class_action_SYNTHREF_k0.10 | LOSO | bandpower_lr | 0.4564 | 0.2657 | 0.0009766 | TRIPWIRE 4-class LOSO > 0.40 — audit before quoting |
| inner_speech | inner | 4class_action_SYNTHREF_k0.10 | within-subject-5fold | bandpower_lr | 0.5548 | 0.2657 | 0.0009766 | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| inner_speech | inner | 4class_action_SYNTHREF_k0.20 | LOSO | bandpower_lr | 0.6524 | 0.2657 | 0.0009766 | TRIPWIRE 4-class LOSO > 0.40 — audit before quoting |
| inner_speech | inner | 4class_action_SYNTHREF_k0.20 | within-subject-5fold | bandpower_lr | 0.7884 | 0.2657 | 0.0009766 | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| inner_speech | inner | 4class_action_SYNTHREF_k0.40 | LOSO | bandpower_lr | 0.7715 | 0.2657 | 0.0009766 | TRIPWIRE 4-class LOSO > 0.40 — audit before quoting |
| inner_speech | inner | 4class_action_SYNTHREF_k0.40 | within-subject-5fold | bandpower_lr | 0.9304 | 0.2657 | 0.0009766 | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| inner_speech | inner | 4class_action_SYNTHREF_k0.80 | LOSO | bandpower_lr | 0.8251 | 0.2657 | 0.0009766 | TRIPWIRE 4-class LOSO > 0.40 — audit before quoting |
| inner_speech | inner | 4class_action_SYNTHREF_k0.80 | within-subject-5fold | bandpower_lr | 0.9807 | 0.2657 | 0.0009766 | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| inner_speech | inner | 4class_action_SYNTH_k0.00 | LOSO | eegnet | 0.2505 | 0.2657 | 0.3594 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.00 | within-subject-5fold | eegnet | 0.2392 | 0.2657 | 0.8984 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.00_r1_logpow | LOSO | eegnet | 0.2518 | 0.2657 | 0.4609 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.00_r1_logpow | within-subject-5fold | eegnet | 0.2440 | 0.2657 | 0.8779 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.00_shallow | LOSO | shallow | 0.2531 | 0.2657 | 0.3223 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.00_shallow | within-subject-5fold | shallow | 0.2407 | 0.2657 | 0.8418 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.05 | LOSO | eegnet | 0.2462 | 0.2657 | 0.7422 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.05 | within-subject-5fold | eegnet | 0.2388 | 0.2657 | 0.8984 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.10 | LOSO | eegnet | 0.2513 | 0.2657 | 0.3047 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.10 | within-subject-5fold | eegnet | 0.2372 | 0.2657 | 0.9053 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.10_r1_logpow | LOSO | eegnet | 0.2463 | 0.2657 | 0.752 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.10_r1_logpow | within-subject-5fold | eegnet | 0.2473 | 0.2657 | 0.7656 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.20 | LOSO | eegnet | 0.2530 | 0.2657 | 0.2344 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.20 | within-subject-5fold | eegnet | 0.2331 | 0.2657 | 0.9629 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.40 | LOSO | eegnet | 0.2459 | 0.2657 | 0.6875 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.40 | within-subject-5fold | eegnet | 0.2322 | 0.2657 | 0.9863 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.40_r1_logpow | LOSO | eegnet | 0.2535 | 0.2657 | 0.3965 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.40_r1_logpow | within-subject-5fold | eegnet | 0.2503 | 0.2657 | 0.6328 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.40_r1_multiband | within-subject-5fold | eegnet | 0.7105 | 0.2657 | 0.0009766 | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| inner_speech | inner | 4class_action_SYNTH_k0.40_shallow | LOSO | shallow | 0.7370 | 0.2657 | 0.0009766 | TRIPWIRE 4-class LOSO > 0.40 — audit before quoting |
| inner_speech | inner | 4class_action_SYNTH_k0.40_shallow | within-subject-5fold | shallow | 0.4590 | 0.2657 | 0.0009766 | above chance (6/10 subjects, group p=0.000977) |
| inner_speech | inner | 4class_action_SYNTH_k0.80 | LOSO | eegnet | 0.2471 | 0.2657 | 0.7188 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.80 | within-subject-5fold | eegnet | 0.2373 | 0.2657 | 0.998 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.80_r1_logpow | LOSO | eegnet | 0.2529 | 0.2657 | 0.3945 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.80_r1_logpow | within-subject-5fold | eegnet | 0.2640 | 0.2657 | 0.2734 | AT CHANCE |
| inner_speech | inner | 4class_action_SYNTH_k0.80_r1_multiband | within-subject-5fold | eegnet | 0.9193 | 0.2657 | 0.0009766 | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| inner_speech | inner | 4class_action_SYNTH_k0.80_shallow | LOSO | shallow | 0.7979 | 0.2657 | 0.0009766 | TRIPWIRE 4-class LOSO > 0.40 — audit before quoting |
| inner_speech | inner | 4class_action_SYNTH_k0.80_shallow | within-subject-5fold | shallow | 0.8254 | 0.2657 | 0.0009766 | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| inner_speech | pronounced | 4class_action | LOSO | eegnet | 0.2511 | 0.2722 | 0.6436 | AT CHANCE |
| inner_speech | pronounced | 4class_action | within-subject-5fold | eegnet | 0.3422 | 0.2722 | 0.001953 | above chance (6/10 subjects, group p=0.00195) |
| inner_speech | pronounced | 4class_action_C8_baseline | within-subject-5fold | eegnet | 0.3422 | 0.2722 | 0.001953 | above chance (6/10 subjects, group p=0.00195) |
| inner_speech | pronounced | 4class_action_C8_c8a_1-8 | within-subject-5fold | eegnet | 0.3494 | 0.2722 | 0.001953 | above chance (7/10 subjects, group p=0.00195) |
| inner_speech | pronounced | 4class_action_C8_c8a_13-20 | within-subject-5fold | eegnet | 0.2615 | 0.2722 | 0.2236 | AT CHANCE |
| inner_speech | pronounced | 4class_action_C8_c8a_20-30 | within-subject-5fold | eegnet | 0.2564 | 0.2722 | 0.2832 | AT CHANCE |
| inner_speech | pronounced | 4class_action_C8_c8a_30-45 | within-subject-5fold | eegnet | 0.2561 | 0.2722 | 0.3164 | AT CHANCE |
| inner_speech | pronounced | 4class_action_C8_c8a_8-13 | within-subject-5fold | eegnet | 0.2368 | 0.2722 | 0.8975 | AT CHANCE |
| inner_speech | pronounced | 4class_action_C8_c8b_central | within-subject-5fold | eegnet | 0.3574 | 0.2722 | 0.001953 | above chance (7/10 subjects, group p=0.00195) |
| inner_speech | pronounced | 4class_action_C8_c8b_exg | within-subject-5fold | eegnet | 0.6665 | 0.2722 | 0.0009766 | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| inner_speech | pronounced | 4class_action_C8_c8b_peripheral | within-subject-5fold | eegnet | 0.4038 | 0.2722 | 0.001953 | above chance (8/10 subjects, group p=0.00195) |
| inner_speech | pronounced | 4class_action_C8_c8c_reject | within-subject-5fold | eegnet | 0.3316 | 0.2739 | 0.001953 | above chance (4/10 subjects, group p=0.00195) |
| inner_speech | pronounced | 4class_action_C8_c8d1_drop_flagged | within-subject-5fold | eegnet | 0.3761 | 0.3065 | n/a | mean above pooled threshold but NOT significant at group level |
| inner_speech | pronounced | 4class_action_C8_c8d2_clean_half | within-subject-5fold | eegnet | 0.3178 | 0.2824 | 0.009766 | above chance (4/10 subjects, group p=0.00977) |
| inner_speech | pronounced | 4class_action_C8_c8d3_dirty_half | within-subject-5fold | eegnet | 0.3444 | 0.2824 | 0.00293 | above chance (4/10 subjects, group p=0.00293) |
| inner_speech | pronounced | 4class_action_C8_c8e_exg_cue | within-subject-5fold | eegnet | 0.4440 | 0.2722 | 0.0009766 | above chance (8/10 subjects, group p=0.000977) |
| inner_speech | pronounced | 4class_action_C8_c8e_exg_eog | within-subject-5fold | eegnet | 0.6007 | 0.2722 | 0.0009766 | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| inner_speech | pronounced | 4class_action_C8_c8e_exg_eog_h | within-subject-5fold | eegnet | 0.5544 | 0.2722 | 0.0009766 | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| inner_speech | pronounced | 4class_action_C8_c8e_exg_eog_v | within-subject-5fold | eegnet | 0.5535 | 0.2722 | 0.0009766 | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| inner_speech | pronounced | 4class_action_C8_c8e_exg_oris | within-subject-5fold | eegnet | 0.6708 | 0.2722 | 0.0009766 | TRIPWIRE within-subject 4-class > 0.55 — audit before quoting |
| inner_speech | pronounced | 4class_action_C8_c8e_exg_ref | within-subject-5fold | eegnet | 0.4379 | 0.2722 | 0.0009766 | above chance (9/10 subjects, group p=0.000977) |
| inner_speech | pronounced | 4class_cue | LOSO | eegnet | 0.2516 | 0.2722 | 0.5293 | AT CHANCE |
| inner_speech | pronounced | 4class_cue | within-subject-5fold | eegnet | 0.2857 | 0.2722 | 0.01172 | above chance (2/10 subjects, group p=0.0117) |
| inner_speech_xparadigm | — | mixed-paradigm-direction | LOSO | eegnet | 0.2487 | 0.2625 | 0.6152 | AT CHANCE |
| inner_speech_xparadigm | — | transfer-imagined->overt | LOSO | eegnet | 0.2439 | 0.2657 | 0.8379 | AT CHANCE |
| inner_speech_xparadigm | — | transfer-overt->imagined | LOSO | eegnet | 0.2685 | 0.2722 | 0.07812 | AT CHANCE |
| karaone | — | 11class_action | LOSO | eegnet | 0.1149 | 0.1028 | 0.0009766 | above chance (3/13 subjects, group p=0.000977) |
| karaone | — | 11class_action | within-subject-5fold | eegnet | 0.1630 | 0.1028 | 0.0002441 | above chance (6/13 subjects, group p=0.000244) |
| karaone | — | 4class_action | LOSO | eegnet | 0.2580 | 0.2787 | 0.1546 | AT CHANCE |
| karaone | — | 4class_action | within-subject-5fold | eegnet | 0.2667 | 0.2787 | 0.2998 | AT CHANCE |
| karaone | — | 7class_action | LOSO | eegnet | 0.1543 | 0.1606 | 0.0957 | AT CHANCE |
| karaone | — | 7class_action | within-subject-5fold | eegnet | 0.1712 | 0.1606 | 0.03992 | above chance (4/13 subjects, group p=0.0399) |
| karaone | — | DIAGNOSTIC_iy_phoneme_only | LOSO | bandpower_lr | 0.5153 | 0.5268 | 0.1157 | AT CHANCE |
| karaone | — | DIAGNOSTIC_iy_phoneme_only | within-subject-5fold | bandpower_lr | 0.5875 | 0.5268 | 0.009593 | above chance (7/14 subjects, group p=0.00959) |
| karaone | — | DIAGNOSTIC_word_vs_phoneme | LOSO | bandpower_lr | 0.5778 | 0.5230 | 0.001159 | above chance (4/14 subjects, group p=0.00116) |
| karaone | — | DIAGNOSTIC_word_vs_phoneme | within-subject-5fold | bandpower_lr | 0.8371 | 0.5230 | 0.0004894 | above chance (14/14 subjects, group p=0.000489) |
| karaone | — | karaone_bilabial | LOSO | bandpower_lr | 0.4876 | 0.5230 | 0.7333 | AT CHANCE |
| karaone | — | karaone_bilabial | within-subject-5fold | bandpower_lr | 0.5783 | 0.5230 | 0.002601 | above chance (7/14 subjects, group p=0.0026) |
| karaone | — | karaone_cv | LOSO | bandpower_lr | 0.4893 | 0.5331 | 0.8817 | AT CHANCE |
| karaone | — | karaone_cv | within-subject-5fold | bandpower_lr | 0.5167 | 0.5331 | 0.3122 | AT CHANCE |
| karaone | — | karaone_iy | LOSO | bandpower_lr | 0.5752 | 0.5230 | 0.0004851 | above chance (5/14 subjects, group p=0.000485) |
| karaone | — | karaone_iy | within-subject-5fold | bandpower_lr | 0.6826 | 0.5230 | 0.0004894 | above chance (12/14 subjects, group p=0.000489) |
| karaone | — | karaone_nasal | LOSO | bandpower_lr | 0.5390 | 0.5230 | 0.014 | above chance (3/14 subjects, group p=0.014) |
| karaone | — | karaone_nasal | within-subject-5fold | bandpower_lr | 0.5836 | 0.5230 | 0.0009387 | above chance (7/14 subjects, group p=0.000939) |
| karaone | — | karaone_uw | LOSO | bandpower_lr | 0.5238 | 0.5330 | 0.01594 | group test significant (p=0.0159) but mean below pooled threshold |
| karaone | — | karaone_uw | within-subject-5fold | bandpower_lr | 0.5467 | 0.5330 | 0.04276 | above chance (2/14 subjects, group p=0.0428) |
| karaone_route_b | — | speech-vs-rest | LOSO | bandpower_lr | 0.9802 | 0.5136 | 0.0004795 | above chance (14/14 subjects, group p=0.00048) |
| karaone_route_b | — | speech-vs-rest | within-subject-5fold | eegnet | 0.9799 | 0.5136 | 0.0004851 | above chance (14/14 subjects, group p=0.000485) |

## Per-subject accuracies

Subjects clearing **their own** exact binomial threshold are **bold**. Each subject is judged at its own fold's n, not at the median n, so the bold count equals the `#>thr` column exactly. The quoted threshold is the median-n one; where fold sizes differ a subject can be bold while sitting just under it.

- `20260721_111305_eegnet_inner_speech_LOSO` (median-n thr 0.325, 1/10 clear): 0.230, **0.350**, 0.240, 0.258, 0.292, 0.315, 0.267, 0.310, 0.283, 0.258
- `20260727_145403_eegnet_inner_speech_LOSO` (median-n thr 0.325, 0/10 clear): 0.290, 0.258, 0.240, 0.192, 0.275, 0.222, 0.225, 0.250, 0.200, 0.292
- `20260727_153100_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.325, 6/10 clear): 0.280, **0.467**, 0.320, **0.367**, **0.325**, 0.241, **0.392**, **0.340**, 0.308, **0.383**
- `20260727_155436_eegnet_karaone_LOSO` (median-n thr 0.375, 0/14 clear): 0.217, 0.208, 0.250, 0.292, 0.208, 0.208, 0.271, 0.312, 0.292, 0.188, 0.292, 0.312, 0.229, 0.333
- `20260727_162658_eegnet_karaone_within-subject-5fold` (median-n thr 0.375, 1/14 clear): 0.217, 0.250, 0.250, 0.292, 0.167, **0.375**, 0.312, 0.167, 0.208, 0.250, 0.292, 0.333, 0.292, 0.267
- `20260727_214016_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.325, 2/10 clear): 0.300, **0.333**, 0.310, **0.325**, 0.283, 0.250, 0.317, 0.230, 0.208, 0.300
- `20260727_214559_eegnet_inner_speech_LOSO` (median-n thr 0.325, 0/10 clear): 0.240, 0.242, 0.230, 0.267, 0.267, 0.231, 0.233, 0.290, 0.258, 0.258
- `20260728_115049_eegnet_karaone_LOSO` (median-n thr 0.553, 14/14 clear): **0.985**, **0.725**, **0.602**, **0.830**, **0.985**, **0.992**, **0.735**, **0.652**, **0.970**, **0.977**, **0.996**, **0.905**, **0.992**, **0.985**
- `20260728_140137_eegnet_karaone_within-subject-5fold` (median-n thr 0.553, 14/14 clear): **0.997**, **0.966**, **0.958**, **0.962**, **0.970**, **0.992**, **0.989**, **0.970**, **0.996**, **0.985**, **0.989**, **0.958**, **0.996**, **0.991**
- `20260728_152259_eegnet_karaone_route_b_LOSO` (median-n thr 0.553, 1/14 clear): 0.503, 0.500, **0.553**, 0.447, 0.511, 0.451, 0.492, 0.462, 0.417, 0.515, 0.504, 0.492, 0.538, 0.482
- `20260728_194653_eegnet_inner_speech_LOSO` (median-n thr 0.300, 0/10 clear): 0.225, 0.258, 0.256, 0.258, 0.254, 0.241, 0.254, 0.235, 0.263, 0.242
- `20260728_213209_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.300, 0/10 clear): 0.255, 0.221, 0.200, 0.275, 0.217, 0.269, 0.250, 0.260, 0.237, 0.208
- `20260728_213351_riemann_inner_speech_LOSO` (median-n thr 0.325, 0/10 clear): 0.240, 0.200, 0.260, 0.250, 0.233, 0.241, 0.292, 0.260, 0.275, 0.233
- `20260728_213827_riemann_inner_speech_LOSO` (median-n thr 0.300, 0/10 clear): 0.265, 0.250, 0.222, 0.275, 0.279, 0.227, 0.283, 0.230, 0.200, 0.258
- `20260728_215249_riemann_karaone_LOSO` (median-n thr 0.375, 0/14 clear): 0.250, 0.146, 0.271, 0.188, 0.229, 0.250, 0.250, 0.250, 0.312, 0.229, 0.250, 0.271, 0.292, 0.250
- `20260728_215905_riemann_karaone_route_b_LOSO` (median-n thr 0.553, 14/14 clear): **0.988**, **0.992**, **0.962**, **0.958**, **0.989**, **0.989**, **0.989**, **0.606**, **0.989**, **0.977**, **0.992**, **0.985**, **0.996**, **0.997**
- `20260728_225027_eegnet_inner_speech_xparadigm_LOSO` (median-n thr 0.292, 0/10 clear): 0.260, 0.256, 0.246, 0.236, 0.278, 0.241, 0.228, 0.220, 0.253, 0.269
- `20260729_005413_eegnet_inner_speech_xparadigm_LOSO` (median-n thr 0.300, 0/10 clear): 0.215, 0.242, 0.278, 0.271, 0.229, 0.208, 0.229, 0.250, 0.246, 0.271
- `20260729_012959_eegnet_inner_speech_xparadigm_LOSO` (median-n thr 0.325, 2/10 clear): **0.330**, **0.325**, 0.260, 0.217, 0.258, 0.296, 0.250, 0.290, 0.242, 0.217
- `20260731_023239_eegnet_inner_speech_LOSO` (median-n thr 0.325, 0/10 clear): 0.290, 0.258, 0.240, 0.192, 0.275, 0.222, 0.225, 0.250, 0.200, 0.292
- `20260731_031810_eegnet_inner_speech_LOSO` (median-n thr 0.325, 0/10 clear): 0.290, 0.258, 0.240, 0.192, 0.275, 0.222, 0.225, 0.250, 0.200, 0.292
- `20260731_081315_eegnet_inner_speech_LOSO` (median-n thr 0.325, 0/10 clear): 0.290, 0.258, 0.240, 0.192, 0.275, 0.222, 0.225, 0.250, 0.200, 0.292
- `20260731_081553_eegnet_karaone_LOSO` (median-n thr 0.375, 0/14 clear): 0.233, 0.208, 0.312, 0.292, 0.208, 0.271, 0.104, 0.250, 0.271, 0.208, 0.292, 0.188, 0.292, 0.267
- `20260731_082335_riemann_karaone_LOSO` (median-n thr 0.375, 0/14 clear): 0.250, 0.146, 0.271, 0.188, 0.229, 0.250, 0.250, 0.250, 0.312, 0.229, 0.250, 0.271, 0.292, 0.250
- `20260731_100855_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.325, 6/10 clear): 0.280, **0.467**, 0.320, **0.367**, **0.325**, 0.241, **0.392**, **0.340**, 0.308, **0.383**
- `20260731_102859_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.325, 7/10 clear): 0.220, **0.500**, **0.330**, 0.292, **0.350**, 0.324, **0.375**, **0.370**, **0.350**, **0.383**
- `20260731_110540_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.325, 0/10 clear): 0.210, 0.258, 0.260, 0.292, 0.242, 0.213, 0.233, 0.210, 0.233, 0.217
- `20260731_113248_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.325, 1/10 clear): 0.200, 0.233, 0.260, 0.225, 0.283, 0.269, **0.333**, 0.220, 0.292, 0.300
- `20260731_115732_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.325, 0/10 clear): 0.260, 0.267, 0.300, 0.233, 0.275, 0.185, 0.250, 0.260, 0.300, 0.233
- `20260731_122611_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.325, 1/10 clear): 0.250, **0.325**, 0.260, 0.250, 0.283, 0.222, 0.233, 0.220, 0.283, 0.233
- `20260731_125155_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.325, 7/10 clear): 0.230, **0.442**, **0.360**, **0.433**, **0.333**, **0.389**, **0.383**, 0.270, 0.283, **0.450**
- `20260731_125523_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.325, 8/10 clear): 0.320, **0.525**, **0.380**, **0.492**, **0.342**, **0.343**, **0.550**, 0.220, **0.408**, **0.458**
- `20260731_130042_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.325, 10/10 clear): **0.520**, **0.825**, **0.590**, **0.825**, **0.425**, **0.500**, **0.800**, **0.630**, **0.817**, **0.733**
- `20260731_130150_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.333, 4/10 clear): 0.309, **0.435**, 0.312, **0.342**, 0.276, 0.243, **0.479**, 0.312, 0.259, **0.349**
- `20260731_131818_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.333, 2/2 clear): **0.358**, **0.394**
- `20260731_132113_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.367, 4/10 clear): 0.354, **0.383**, 0.292, 0.233, **0.367**, **0.365**, 0.200, 0.333, **0.367**, 0.283
- `20260731_133046_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.367, 4/10 clear): 0.312, **0.383**, 0.271, **0.483**, 0.267, 0.327, **0.367**, 0.333, 0.233, **0.467**
- `20260731_134948_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.325, 10/10 clear): **0.420**, **0.742**, **0.570**, **0.742**, **0.358**, **0.389**, **0.858**, **0.520**, **0.767**, **0.642**
- `20260731_135052_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.325, 8/10 clear): **0.390**, **0.567**, **0.500**, **0.725**, 0.292, 0.306, **0.767**, **0.590**, **0.758**, **0.650**
- `20260731_135144_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.325, 8/10 clear): 0.290, **0.625**, **0.550**, **0.733**, **0.400**, 0.315, **0.758**, **0.480**, **0.733**, **0.650**
- `20260731_135236_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.325, 10/10 clear): **0.630**, **0.817**, **0.570**, **0.792**, **0.483**, **0.481**, **0.833**, **0.560**, **0.850**, **0.692**
- `20260731_135327_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.325, 9/10 clear): 0.260, **0.517**, **0.390**, **0.483**, **0.425**, **0.370**, **0.658**, **0.450**, **0.392**, **0.433**
- `20260731_135421_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.325, 8/10 clear): **0.420**, **0.733**, **0.360**, **0.350**, 0.317, 0.287, **0.408**, **0.640**, **0.508**, **0.417**
- `20260731_135716_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.325, 9/10 clear): 0.260, **0.517**, **0.390**, **0.483**, **0.425**, **0.370**, **0.658**, **0.450**, **0.392**, **0.433**
- `20260731_211935_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.300, 0/10 clear): 0.255, 0.221, 0.200, 0.275, 0.217, 0.269, 0.250, 0.260, 0.237, 0.208
- `20260731_220123_eegnet_inner_speech_LOSO` (median-n thr 0.300, 0/10 clear): 0.225, 0.258, 0.256, 0.221, 0.279, 0.259, 0.242, 0.265, 0.246, 0.254
- `20260731_232124_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.300, 0/10 clear): 0.245, 0.221, 0.183, 0.246, 0.246, 0.250, 0.237, 0.245, 0.246, 0.254
- `20260731_235422_eegnet_inner_speech_LOSO` (median-n thr 0.300, 0/10 clear): 0.225, 0.250, 0.228, 0.217, 0.267, 0.269, 0.267, 0.250, 0.258, 0.242
- `20260801_000329_bandpower_lr_inner_speech_within-subject-5fold` (median-n thr 0.300, 1/10 clear): 0.280, 0.275, **0.350**, 0.221, 0.275, 0.255, 0.254, 0.200, 0.258, 0.287
- `20260801_000345_bandpower_lr_inner_speech_LOSO` (median-n thr 0.300, 0/10 clear): 0.245, 0.267, 0.233, 0.250, 0.279, 0.292, 0.233, 0.260, 0.204, 0.225
- `20260801_000405_bandpower_lr_inner_speech_within-subject-5fold` (median-n thr 0.300, 7/10 clear): **0.370**, 0.283, **0.478**, **0.396**, **0.383**, 0.282, **0.404**, 0.295, **0.417**, **0.308**
- `20260801_000424_bandpower_lr_inner_speech_LOSO` (median-n thr 0.300, 7/10 clear): **0.385**, **0.300**, **0.344**, 0.250, **0.421**, **0.333**, **0.354**, 0.265, **0.346**, 0.283
- `20260801_000443_bandpower_lr_inner_speech_within-subject-5fold` (median-n thr 0.300, 10/10 clear): **0.610**, **0.325**, **0.694**, **0.671**, **0.613**, **0.389**, **0.662**, **0.450**, **0.713**, **0.421**
- `20260801_000503_bandpower_lr_inner_speech_LOSO` (median-n thr 0.300, 9/10 clear): **0.525**, **0.350**, **0.561**, 0.271, **0.596**, **0.412**, **0.608**, **0.320**, **0.521**, **0.400**
- `20260801_000525_bandpower_lr_inner_speech_within-subject-5fold` (median-n thr 0.300, 10/10 clear): **0.915**, **0.504**, **0.961**, **0.925**, **0.775**, **0.500**, **0.950**, **0.700**, **0.929**, **0.725**
- `20260801_000557_bandpower_lr_inner_speech_LOSO` (median-n thr 0.300, 10/10 clear): **0.775**, **0.442**, **0.950**, **0.408**, **0.787**, **0.569**, **0.808**, **0.505**, **0.729**, **0.550**
- `20260801_000621_bandpower_lr_inner_speech_within-subject-5fold` (median-n thr 0.300, 10/10 clear): **0.995**, **0.775**, **1.000**, **0.988**, **0.958**, **0.755**, **0.996**, **0.900**, **0.996**, **0.942**
- `20260801_000717_bandpower_lr_inner_speech_LOSO` (median-n thr 0.300, 10/10 clear): **0.875**, **0.654**, **1.000**, **0.504**, **0.858**, **0.755**, **0.817**, **0.615**, **0.892**, **0.746**
- `20260801_000833_bandpower_lr_inner_speech_within-subject-5fold` (median-n thr 0.300, 10/10 clear): **1.000**, **0.933**, **1.000**, **1.000**, **1.000**, **0.907**, **1.000**, **0.970**, **1.000**, **0.996**
- `20260801_000900_bandpower_lr_inner_speech_LOSO` (median-n thr 0.300, 10/10 clear): **0.960**, **0.842**, **1.000**, **0.517**, **0.887**, **0.806**, **0.754**, **0.635**, **0.963**, **0.887**
- `20260801_000919_bandpower_lr_inner_speech_within-subject-5fold` (median-n thr 0.300, 1/10 clear): 0.275, 0.271, **0.322**, 0.242, 0.283, 0.255, 0.267, 0.215, 0.263, 0.287
- `20260801_001020_bandpower_lr_inner_speech_LOSO` (median-n thr 0.300, 1/10 clear): 0.250, 0.283, 0.228, 0.250, 0.283, **0.333**, 0.250, 0.260, 0.212, 0.242
- `20260801_001107_bandpower_lr_inner_speech_within-subject-5fold` (median-n thr 0.300, 1/10 clear): 0.290, 0.271, **0.328**, 0.263, 0.296, 0.255, 0.279, 0.230, 0.263, 0.287
- `20260801_001203_bandpower_lr_inner_speech_LOSO` (median-n thr 0.300, 2/10 clear): 0.290, 0.279, 0.244, 0.250, **0.329**, **0.338**, 0.263, 0.255, 0.229, 0.258
- `20260801_001247_bandpower_lr_inner_speech_within-subject-5fold` (median-n thr 0.300, 3/10 clear): **0.305**, 0.271, **0.350**, 0.287, **0.321**, 0.269, 0.296, 0.245, 0.296, 0.287
- `20260801_001314_bandpower_lr_inner_speech_LOSO` (median-n thr 0.300, 3/10 clear): **0.325**, 0.275, 0.267, 0.250, **0.367**, **0.347**, 0.275, 0.245, 0.275, 0.275
- `20260801_011404_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.300, 0/10 clear): 0.245, 0.221, 0.189, 0.258, 0.217, 0.213, 0.254, 0.250, 0.229, 0.246
- `20260801_014821_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.300, 0/10 clear): 0.250, 0.221, 0.183, 0.254, 0.233, 0.264, 0.217, 0.200, 0.233, 0.275
- `20260801_022037_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.300, 0/10 clear): 0.255, 0.221, 0.200, 0.275, 0.212, 0.231, 0.221, 0.290, 0.221, 0.246
- `20260801_025331_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.300, 0/10 clear): 0.255, 0.221, 0.200, 0.275, 0.212, 0.269, 0.250, 0.260, 0.237, 0.208
- `20260801_032651_eegnet_inner_speech_LOSO` (median-n thr 0.300, 0/10 clear): 0.225, 0.283, 0.261, 0.263, 0.258, 0.241, 0.246, 0.245, 0.233, 0.204
- `20260801_044112_eegnet_inner_speech_LOSO` (median-n thr 0.300, 0/10 clear): 0.225, 0.275, 0.256, 0.263, 0.254, 0.241, 0.250, 0.250, 0.250, 0.267
- `20260801_055307_eegnet_inner_speech_LOSO` (median-n thr 0.300, 0/10 clear): 0.220, 0.263, 0.256, 0.263, 0.254, 0.236, 0.250, 0.255, 0.250, 0.267
- `20260801_070532_eegnet_inner_speech_LOSO` (median-n thr 0.300, 0/10 clear): 0.220, 0.250, 0.239, 0.229, 0.254, 0.269, 0.258, 0.255, 0.254, 0.233
- `20260802_002528_shallow_inner_speech_within-subject-5fold` (median-n thr 0.300, 9/10 clear): **0.990**, 0.271, **0.972**, **0.971**, **0.950**, **0.361**, **0.988**, **0.885**, **0.992**, **0.875**
- `20260802_002649_bandpower_lr_inner_speech_within-subject-5fold` (median-n thr 0.300, 1/10 clear): 0.280, 0.275, **0.350**, 0.221, 0.275, 0.255, 0.254, 0.200, 0.258, 0.287
- `20260802_002803_bandpower_lr_inner_speech_within-subject-5fold` (median-n thr 0.300, 1/10 clear): 0.280, 0.275, **0.350**, 0.221, 0.275, 0.255, 0.254, 0.200, 0.258, 0.287
- `20260802_002817_bandpower_lr_inner_speech_LOSO` (median-n thr 0.300, 0/10 clear): 0.245, 0.267, 0.233, 0.250, 0.279, 0.292, 0.233, 0.260, 0.204, 0.225
- `20260802_002846_bandpower_lr_inner_speech_within-subject-5fold` (median-n thr 0.300, 2/10 clear): 0.225, **0.329**, 0.278, **0.321**, 0.229, 0.213, 0.287, 0.225, 0.233, 0.254
- `20260802_002905_bandpower_lr_inner_speech_LOSO` (median-n thr 0.300, 0/10 clear): 0.285, 0.246, 0.239, 0.263, 0.279, 0.227, 0.283, 0.260, 0.263, 0.246
- `20260802_003003_shallow_inner_speech_LOSO` (median-n thr 0.300, 10/10 clear): **0.760**, **0.912**, **0.994**, **0.604**, **0.871**, **0.847**, **0.863**, **0.415**, **0.796**, **0.917**
- `20260802_004040_shallow_inner_speech_within-subject-5fold` (median-n thr 0.300, 0/10 clear): 0.210, 0.250, 0.244, 0.208, 0.246, 0.208, 0.292, 0.290, 0.225, 0.233
- `20260802_004518_shallow_inner_speech_LOSO` (median-n thr 0.300, 1/10 clear): 0.235, 0.271, 0.222, **0.300**, 0.258, 0.259, 0.254, 0.265, 0.208, 0.258
- `20260802_005413_shallow_inner_speech_within-subject-5fold` (median-n thr 0.300, 6/10 clear): **0.415**, 0.258, **0.628**, **0.562**, **0.650**, 0.282, **0.546**, 0.290, **0.683**, 0.275
- `20260802_010013_shallow_inner_speech_LOSO` (median-n thr 0.300, 10/10 clear): **0.895**, **0.688**, **0.983**, **0.629**, **0.908**, **0.667**, **0.912**, **0.375**, **0.621**, **0.692**
- `20260802_010719_eegnet_karaone_route_b_LOSO` (median-n thr 0.553, 13/14 clear): **0.921**, **0.592**, **0.602**, **0.830**, **0.970**, 0.500, **0.674**, **0.845**, **0.985**, **0.996**, **0.970**, **0.826**, **0.992**, **0.964**
- `20260802_015809_eegnet_karaone_route_b_LOSO` (median-n thr 0.553, 14/14 clear): **0.985**, **0.664**, **0.962**, **0.985**, **0.989**, **0.989**, **0.758**, **0.833**, **0.913**, **0.973**, **0.920**, **0.992**, **0.973**, **0.958**
- `20260802_030314_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 12/14 clear): **0.609**, **0.656**, **0.587**, **0.652**, **0.644**, 0.500, **0.621**, **0.689**, **0.788**, **0.667**, **0.795**, 0.549, **0.648**, **0.715**
- `20260802_030642_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 14/14 clear): **0.988**, **0.996**, **0.985**, **0.989**, **0.996**, **0.989**, **0.947**, **0.879**, **0.989**, **0.996**, **0.992**, **0.981**, **0.996**, **1.000**
- `20260802_030707_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 8/14 clear): 0.491, **0.752**, 0.492, **0.758**, **0.750**, 0.496, 0.538, 0.504, **0.905**, **0.811**, **0.924**, 0.519, **0.860**, **0.694**
- `20260802_030711_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 14/14 clear): **0.988**, **0.996**, **0.989**, **0.985**, **0.992**, **0.989**, **0.973**, **0.818**, **0.989**, **0.996**, **0.992**, **0.985**, **0.992**, **1.000**
- `20260802_030714_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 14/14 clear): **0.988**, **0.992**, **0.985**, **0.989**, **0.989**, **0.989**, **0.989**, **0.742**, **0.989**, **0.989**, **0.989**, **0.989**, **0.989**, **1.000**
- `20260802_043751_bandpower_lr_karaone_LOSO` (median-n thr 0.594, 1/14 clear): 0.483, 0.479, **0.594**, 0.542, 0.510, 0.479, 0.490, 0.500, 0.500, 0.438, 0.490, 0.500, 0.531, 0.525
- `20260802_043752_bandpower_lr_karaone_LOSO` (median-n thr 0.594, 0/14 clear): 0.492, 0.490, 0.396, 0.510, 0.469, 0.500, 0.448, 0.406, 0.490, 0.510, 0.521, 0.521, 0.510, 0.500
- `20260802_043752_bandpower_lr_karaone_within-subject-5fold` (median-n thr 0.594, 7/14 clear): 0.517, 0.552, **0.698**, 0.510, **0.594**, **0.656**, 0.542, **0.677**, **0.688**, 0.542, **0.594**, 0.531, 0.479, **0.592**
- `20260802_043753_bandpower_lr_karaone_LOSO` (median-n thr 0.594, 4/14 clear): 0.508, 0.511, **0.781**, 0.562, **0.594**, 0.542, 0.531, **0.740**, **0.604**, 0.521, 0.562, 0.500, 0.521, 0.500
- `20260802_043753_bandpower_lr_karaone_within-subject-5fold` (median-n thr 0.594, 7/14 clear): **0.600**, 0.521, 0.573, **0.656**, 0.531, **0.677**, **0.656**, **0.594**, 0.427, **0.646**, 0.583, 0.552, **0.604**, 0.475
- `20260802_043754_bandpower_lr_karaone_LOSO` (median-n thr 0.646, 1/14 clear): 0.533, 0.479, **0.646**, 0.417, 0.396, 0.604, 0.583, 0.542, 0.521, 0.479, 0.396, 0.417, 0.375, 0.600
- `20260802_043754_bandpower_lr_karaone_within-subject-5fold` (median-n thr 0.594, 12/14 clear): **0.608**, **0.606**, **0.812**, **0.708**, 0.542, **0.708**, **0.729**, **0.865**, **0.750**, **0.615**, **0.635**, 0.573, **0.688**, **0.717**
- `20260802_043755_bandpower_lr_karaone_LOSO` (median-n thr 0.646, 0/14 clear): 0.533, 0.500, 0.375, 0.542, 0.479, 0.521, 0.354, 0.458, 0.458, 0.521, 0.438, 0.375, 0.500, 0.517
- `20260802_043755_bandpower_lr_karaone_within-subject-5fold` (median-n thr 0.646, 3/14 clear): 0.500, 0.604, **0.750**, **0.667**, 0.458, 0.562, **0.812**, 0.562, 0.458, 0.438, 0.396, 0.417, 0.500, 0.467
- `20260802_043756_bandpower_lr_karaone_LOSO` (median-n thr 0.646, 0/14 clear): 0.500, 0.413, 0.438, 0.542, 0.458, 0.396, 0.562, 0.542, 0.458, 0.521, 0.542, 0.438, 0.542, 0.500
- `20260802_043756_bandpower_lr_karaone_within-subject-5fold` (median-n thr 0.646, 3/14 clear): 0.483, 0.326, **0.667**, 0.604, 0.417, 0.438, **0.688**, **0.646**, 0.458, 0.417, 0.500, 0.562, 0.479, 0.550
- `20260802_043837_bandpower_lr_karaone_LOSO` (median-n thr 0.594, 3/14 clear): 0.508, 0.552, **0.635**, **0.604**, 0.562, 0.479, **0.635**, 0.500, 0.500, 0.573, 0.542, 0.448, 0.531, 0.475
- `20260802_044054_bandpower_lr_karaone_LOSO` (median-n thr 0.594, 1/14 clear): 0.492, 0.552, **0.594**, 0.542, 0.531, 0.500, 0.531, 0.510, 0.500, 0.469, 0.531, 0.479, 0.510, 0.525
- `20260802_044054_bandpower_lr_karaone_LOSO__2` (median-n thr 0.594, 1/14 clear): 0.483, 0.479, **0.594**, 0.542, 0.510, 0.479, 0.490, 0.500, 0.500, 0.438, 0.490, 0.500, 0.531, 0.525
- `20260802_044055_bandpower_lr_karaone_LOSO` (median-n thr 0.594, 0/14 clear): 0.442, 0.542, 0.500, 0.365, 0.521, 0.469, 0.417, 0.479, 0.490, 0.500, 0.510, 0.500, 0.552, 0.542
- `20260802_044055_bandpower_lr_karaone_LOSO__2` (median-n thr 0.594, 0/14 clear): 0.492, 0.490, 0.396, 0.510, 0.469, 0.500, 0.448, 0.406, 0.490, 0.510, 0.521, 0.521, 0.510, 0.500
- `20260802_044055_bandpower_lr_karaone_within-subject-5fold` (median-n thr 0.594, 2/14 clear): 0.508, 0.438, **0.656**, 0.448, 0.479, 0.531, 0.573, 0.573, **0.615**, 0.469, 0.458, 0.531, 0.521, 0.542
- `20260802_044055_bandpower_lr_karaone_within-subject-5fold__2` (median-n thr 0.594, 7/14 clear): 0.517, 0.552, **0.698**, 0.510, **0.594**, **0.656**, 0.542, **0.677**, **0.688**, 0.542, **0.594**, 0.531, 0.479, **0.592**
- `20260802_044056_bandpower_lr_karaone_LOSO` (median-n thr 0.594, 5/14 clear): 0.525, 0.532, **0.771**, 0.542, 0.531, **0.635**, 0.521, **0.625**, **0.625**, 0.531, **0.635**, 0.510, 0.510, 0.558
- `20260802_044056_bandpower_lr_karaone_LOSO__2` (median-n thr 0.594, 4/14 clear): 0.508, 0.511, **0.781**, 0.562, **0.594**, 0.542, 0.531, **0.740**, **0.604**, 0.521, 0.562, 0.500, 0.521, 0.500
- `20260802_044056_bandpower_lr_karaone_within-subject-5fold` (median-n thr 0.594, 4/14 clear): 0.558, 0.500, 0.562, **0.594**, 0.521, 0.531, 0.573, 0.531, 0.479, **0.594**, 0.469, 0.542, **0.594**, **0.600**
- `20260802_044056_bandpower_lr_karaone_within-subject-5fold__2` (median-n thr 0.594, 7/14 clear): **0.600**, 0.521, 0.573, **0.656**, 0.531, **0.677**, **0.656**, **0.594**, 0.427, **0.646**, 0.583, 0.552, **0.604**, 0.475
- `20260802_044057_bandpower_lr_karaone_LOSO` (median-n thr 0.646, 0/14 clear): 0.533, 0.583, 0.542, 0.521, 0.479, 0.583, 0.479, 0.521, 0.604, 0.479, 0.479, 0.479, 0.500, 0.550
- `20260802_044057_bandpower_lr_karaone_LOSO__2` (median-n thr 0.646, 1/14 clear): 0.533, 0.479, **0.646**, 0.417, 0.396, 0.604, 0.583, 0.542, 0.521, 0.479, 0.396, 0.417, 0.375, 0.600
- `20260802_044057_bandpower_lr_karaone_within-subject-5fold` (median-n thr 0.594, 10/14 clear): 0.525, 0.564, **0.760**, **0.615**, **0.604**, **0.594**, 0.542, **0.833**, **0.677**, **0.604**, **0.646**, 0.490, **0.677**, **0.658**
- `20260802_044057_bandpower_lr_karaone_within-subject-5fold__2` (median-n thr 0.594, 12/14 clear): **0.608**, **0.606**, **0.812**, **0.708**, 0.542, **0.708**, **0.729**, **0.865**, **0.750**, **0.615**, **0.635**, 0.573, **0.688**, **0.717**
- `20260802_044057_bandpower_lr_karaone_within-subject-5fold__3` (median-n thr 0.646, 2/14 clear): 0.533, 0.500, **0.771**, 0.583, 0.438, 0.562, 0.562, **0.646**, 0.583, 0.521, 0.438, 0.333, 0.583, 0.600
- `20260802_044058_bandpower_lr_karaone_LOSO` (median-n thr 0.646, 0/14 clear): 0.533, 0.500, 0.375, 0.542, 0.479, 0.521, 0.354, 0.458, 0.458, 0.521, 0.438, 0.375, 0.500, 0.517
- `20260802_044058_bandpower_lr_karaone_LOSO__2` (median-n thr 0.646, 0/14 clear): 0.500, 0.413, 0.438, 0.542, 0.458, 0.396, 0.562, 0.542, 0.458, 0.521, 0.542, 0.438, 0.542, 0.500
- `20260802_044058_bandpower_lr_karaone_within-subject-5fold` (median-n thr 0.646, 3/14 clear): 0.500, 0.604, **0.750**, **0.667**, 0.458, 0.562, **0.812**, 0.562, 0.458, 0.438, 0.396, 0.417, 0.500, 0.467
- `20260802_044058_bandpower_lr_karaone_within-subject-5fold__2` (median-n thr 0.646, 0/14 clear): 0.450, 0.500, 0.542, 0.583, 0.479, 0.583, 0.458, 0.521, 0.521, 0.438, 0.396, 0.625, 0.562, 0.533
- `20260802_044059_bandpower_lr_karaone_within-subject-5fold` (median-n thr 0.646, 3/14 clear): 0.483, 0.326, **0.667**, 0.604, 0.417, 0.438, **0.688**, **0.646**, 0.458, 0.417, 0.500, 0.562, 0.479, 0.550
- `20260802_044131_bandpower_lr_karaone_LOSO` (median-n thr 0.594, 1/14 clear): 0.517, 0.521, **0.635**, 0.573, 0.510, 0.396, 0.500, 0.500, 0.458, 0.479, 0.448, 0.500, 0.542, 0.500
- `20260802_044131_bandpower_lr_karaone_LOSO__2` (median-n thr 0.594, 3/14 clear): 0.508, 0.552, **0.635**, **0.604**, 0.562, 0.479, **0.635**, 0.500, 0.500, 0.573, 0.542, 0.448, 0.531, 0.475
- `20260802_044823_bandpower_lr_karaone_LOSO` (median-n thr 0.594, 4/14 clear): 0.517, **0.594**, 0.583, 0.500, 0.562, **0.698**, 0.562, 0.490, **0.625**, 0.583, **0.594**, 0.562, 0.500, 0.508
- `20260802_044824_bandpower_lr_karaone_LOSO` (median-n thr 0.594, 4/14 clear): 0.467, 0.573, **0.698**, **0.604**, **0.635**, **0.771**, 0.552, 0.562, 0.521, 0.552, 0.573, 0.542, 0.531, 0.508
- `20260802_044825_bandpower_lr_karaone_within-subject-5fold` (median-n thr 0.594, 14/14 clear): **0.600**, **0.771**, **0.719**, **0.667**, **0.750**, **0.719**, **0.688**, **0.854**, **0.833**, **0.771**, **0.771**, **0.604**, **0.750**, **0.858**
- `20260802_044826_bandpower_lr_karaone_within-subject-5fold` (median-n thr 0.594, 14/14 clear): **0.708**, **0.792**, **0.875**, **0.760**, **0.771**, **0.812**, **0.938**, **0.948**, **0.854**, **0.896**, **0.833**, **0.812**, **0.802**, **0.917**
- `20260802_044951_bandpower_lr_karaone_LOSO` (median-n thr 0.611, 0/14 clear): 0.478, 0.500, 0.514, 0.472, 0.500, 0.500, 0.486, 0.528, 0.472, 0.458, 0.597, 0.500, 0.514, 0.567
- `20260802_044951_bandpower_lr_karaone_LOSO__2` (median-n thr 0.611, 0/14 clear): 0.533, 0.486, 0.583, 0.542, 0.431, 0.472, 0.542, 0.597, 0.528, 0.458, 0.542, 0.472, 0.472, 0.556
- `20260802_044952_bandpower_lr_karaone_within-subject-5fold` (median-n thr 0.611, 5/14 clear): **0.600**, 0.486, **0.764**, 0.583, 0.375, **0.611**, 0.528, **0.625**, 0.542, 0.486, **0.611**, 0.458, 0.528, 0.533
- `20260802_044952_bandpower_lr_karaone_within-subject-5fold__2` (median-n thr 0.611, 7/14 clear): 0.556, 0.597, **0.694**, 0.542, 0.361, **0.667**, **0.625**, **0.806**, **0.653**, 0.431, 0.528, 0.500, **0.667**, **0.600**
- `20260802_055206_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 12/14 clear): **0.609**, **0.656**, **0.587**, **0.652**, **0.644**, 0.500, **0.621**, **0.689**, **0.788**, **0.667**, **0.795**, 0.549, **0.648**, **0.715**
- `20260802_055207_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 9/14 clear): 0.497, **0.569**, 0.511, **0.670**, **0.708**, 0.527, 0.515, **0.576**, **0.674**, **0.636**, **0.708**, 0.485, **0.625**, **0.552**
- `20260802_055207_bandpower_lr_karaone_route_b_LOSO__2` (median-n thr 0.553, 11/14 clear): 0.545, **0.592**, **0.553**, **0.667**, **0.727**, **0.621**, 0.504, **0.633**, **0.652**, **0.587**, **0.553**, 0.504, **0.621**, **0.600**
- `20260802_055207_bandpower_lr_karaone_route_b_LOSO__3` (median-n thr 0.553, 12/14 clear): **0.594**, **0.576**, **0.598**, **0.784**, **0.727**, 0.530, **0.614**, **0.811**, **0.598**, **0.614**, **0.765**, 0.527, **0.614**, **0.612**
- `20260802_055208_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 11/14 clear): **0.585**, **0.595**, 0.523, **0.606**, **0.606**, 0.508, **0.595**, **0.667**, **0.580**, **0.580**, **0.659**, 0.496, **0.553**, **0.667**
- `20260802_055208_bandpower_lr_karaone_route_b_LOSO__2` (median-n thr 0.553, 9/14 clear): **0.582**, 0.531, **0.580**, **0.689**, **0.674**, 0.527, **0.598**, 0.511, **0.780**, 0.519, **0.678**, 0.500, **0.602**, **0.676**
- `20260802_055208_bandpower_lr_karaone_route_b_LOSO__3` (median-n thr 0.553, 7/14 clear): **0.667**, **0.611**, 0.511, **0.640**, **0.648**, 0.515, 0.508, 0.508, **0.602**, 0.504, 0.545, 0.492, **0.568**, **0.688**
- `20260802_055237_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 11/14 clear): **0.576**, **0.653**, 0.542, **0.595**, **0.633**, 0.508, **0.580**, **0.712**, **0.761**, **0.636**, **0.716**, 0.538, **0.644**, **0.703**
- `20260802_055237_bandpower_lr_karaone_route_b_LOSO__2` (median-n thr 0.553, 11/14 clear): **0.594**, **0.695**, 0.549, **0.614**, **0.617**, 0.504, **0.614**, **0.720**, **0.773**, **0.659**, **0.739**, 0.530, **0.636**, **0.697**
- `20260802_055238_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 10/14 clear): 0.545, **0.580**, **0.561**, **0.655**, **0.727**, **0.625**, 0.515, **0.621**, **0.644**, **0.587**, 0.549, 0.508, **0.621**, **0.594**
- `20260802_055238_bandpower_lr_karaone_route_b_LOSO__2` (median-n thr 0.553, 12/14 clear): **0.591**, **0.576**, **0.591**, **0.780**, **0.727**, 0.538, **0.621**, **0.807**, **0.598**, **0.614**, **0.773**, 0.534, **0.617**, **0.609**
- `20260802_055239_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 11/14 clear): **0.591**, **0.618**, 0.527, **0.595**, **0.606**, 0.508, **0.595**, **0.655**, **0.583**, **0.587**, **0.663**, 0.496, **0.561**, **0.673**
- `20260802_055239_bandpower_lr_karaone_route_b_LOSO__2` (median-n thr 0.553, 9/14 clear): **0.570**, 0.531, **0.572**, **0.693**, **0.670**, 0.527, **0.595**, 0.511, **0.769**, 0.523, **0.674**, 0.500, **0.602**, **0.679**
- `20260802_055239_bandpower_lr_karaone_route_b_LOSO__3` (median-n thr 0.553, 7/14 clear): **0.673**, **0.607**, 0.519, **0.640**, **0.652**, 0.515, 0.511, 0.519, **0.602**, 0.515, 0.542, 0.496, **0.576**, **0.688**
- `20260802_055540_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 12/14 clear): **0.609**, **0.656**, **0.587**, **0.652**, **0.644**, 0.500, **0.621**, **0.689**, **0.788**, **0.667**, **0.795**, 0.549, **0.648**, **0.715**
- `20260802_055541_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 9/14 clear): 0.497, **0.569**, 0.511, **0.670**, **0.708**, 0.527, 0.515, **0.576**, **0.674**, **0.636**, **0.708**, 0.485, **0.625**, **0.552**
- `20260802_055541_bandpower_lr_karaone_route_b_LOSO__2` (median-n thr 0.553, 11/14 clear): 0.545, **0.592**, **0.553**, **0.667**, **0.727**, **0.621**, 0.504, **0.633**, **0.652**, **0.587**, **0.553**, 0.504, **0.621**, **0.600**
- `20260802_055541_bandpower_lr_karaone_route_b_LOSO__3` (median-n thr 0.553, 12/14 clear): **0.594**, **0.576**, **0.598**, **0.784**, **0.727**, 0.530, **0.614**, **0.811**, **0.598**, **0.614**, **0.765**, 0.527, **0.614**, **0.612**
- `20260802_055542_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 11/14 clear): **0.585**, **0.595**, 0.523, **0.606**, **0.606**, 0.508, **0.595**, **0.667**, **0.580**, **0.580**, **0.659**, 0.496, **0.553**, **0.667**
- `20260802_055542_bandpower_lr_karaone_route_b_LOSO__2` (median-n thr 0.553, 9/14 clear): **0.582**, 0.531, **0.580**, **0.689**, **0.674**, 0.527, **0.598**, 0.511, **0.780**, 0.519, **0.678**, 0.500, **0.602**, **0.676**
- `20260802_055542_bandpower_lr_karaone_route_b_LOSO__3` (median-n thr 0.553, 7/14 clear): **0.667**, **0.611**, 0.511, **0.640**, **0.648**, 0.515, 0.508, 0.508, **0.602**, 0.504, 0.545, 0.492, **0.568**, **0.688**
- `20260802_055610_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 11/14 clear): **0.576**, **0.653**, 0.542, **0.595**, **0.633**, 0.508, **0.580**, **0.712**, **0.761**, **0.636**, **0.716**, 0.538, **0.644**, **0.703**
- `20260802_055611_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 11/14 clear): **0.594**, **0.695**, 0.549, **0.614**, **0.617**, 0.504, **0.614**, **0.720**, **0.773**, **0.659**, **0.739**, 0.530, **0.636**, **0.697**
- `20260802_055611_bandpower_lr_karaone_route_b_LOSO__2` (median-n thr 0.553, 10/14 clear): 0.545, **0.580**, **0.561**, **0.655**, **0.727**, **0.625**, 0.515, **0.621**, **0.644**, **0.587**, 0.549, 0.508, **0.621**, **0.594**
- `20260802_055612_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 12/14 clear): **0.591**, **0.576**, **0.591**, **0.780**, **0.727**, 0.538, **0.621**, **0.807**, **0.598**, **0.614**, **0.773**, 0.534, **0.617**, **0.609**
- `20260802_055612_bandpower_lr_karaone_route_b_LOSO__2` (median-n thr 0.553, 11/14 clear): **0.591**, **0.618**, 0.527, **0.595**, **0.606**, 0.508, **0.595**, **0.655**, **0.583**, **0.587**, **0.663**, 0.496, **0.561**, **0.673**
- `20260802_055612_bandpower_lr_karaone_route_b_LOSO__3` (median-n thr 0.553, 9/14 clear): **0.570**, 0.531, **0.572**, **0.693**, **0.670**, 0.527, **0.595**, 0.511, **0.769**, 0.523, **0.674**, 0.500, **0.602**, **0.679**
- `20260802_055612_bandpower_lr_karaone_route_b_LOSO__4` (median-n thr 0.553, 7/14 clear): **0.673**, **0.607**, 0.519, **0.640**, **0.652**, 0.515, 0.511, 0.519, **0.602**, 0.515, 0.542, 0.496, **0.576**, **0.688**
- `20260802_055812_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 3/4 clear): 0.508, **0.553**, **0.633**, **0.576**
- `20260802_055813_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 1/4 clear): 0.515, 0.489, **0.557**, 0.492
- `20260802_055814_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 3/4 clear): 0.527, **0.659**, **0.697**, **0.636**
- `20260802_055816_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 3/4 clear): **0.602**, 0.511, **0.693**, **0.557**
- `20260802_055816_bandpower_lr_karaone_route_b_LOSO__2` (median-n thr 0.553, 1/4 clear): 0.462, 0.458, **0.587**, 0.538
- `20260802_055911_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 3/4 clear): 0.508, **0.553**, **0.633**, **0.576**
- `20260802_055912_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 1/4 clear): 0.515, 0.489, **0.557**, 0.492
- `20260802_055913_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 3/4 clear): 0.527, **0.659**, **0.697**, **0.636**
- `20260802_055914_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 3/4 clear): **0.602**, 0.511, **0.693**, **0.557**
- `20260802_055915_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 1/4 clear): 0.462, 0.458, **0.587**, 0.538
- `20260802_055916_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 3/4 clear): 0.504, **0.602**, **0.602**, **0.591**
- `20260802_055917_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 1/4 clear): 0.470, 0.481, 0.542, **0.617**
- `20260802_060017_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 3/4 clear): 0.508, **0.553**, **0.633**, **0.576**
- `20260802_060017_bandpower_lr_karaone_route_b_LOSO__2` (median-n thr 0.553, 1/4 clear): 0.496, 0.492, **0.564**, 0.515
- `20260802_060017_bandpower_lr_karaone_route_b_LOSO__3` (median-n thr 0.553, 3/4 clear): **0.625**, 0.489, **0.568**, **0.568**
- `20260802_060017_bandpower_lr_karaone_route_b_LOSO__4` (median-n thr 0.553, 1/4 clear): 0.530, 0.504, 0.515, **0.561**
- `20260802_060017_bandpower_lr_karaone_route_b_LOSO__5` (median-n thr 0.553, 2/4 clear): **0.572**, 0.519, **0.697**, 0.398
- `20260802_060017_bandpower_lr_karaone_route_b_LOSO__6` (median-n thr 0.553, 2/4 clear): **0.553**, 0.500, **0.712**, 0.489
- `20260802_060018_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 0/4 clear): 0.523, 0.504, 0.542, 0.390
- `20260802_060019_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 1/4 clear): 0.515, 0.489, **0.557**, 0.492
- `20260802_060020_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 3/4 clear): 0.527, **0.659**, **0.697**, **0.636**
- `20260802_060020_bandpower_lr_karaone_route_b_LOSO__2` (median-n thr 0.553, 3/4 clear): 0.523, **0.655**, **0.739**, **0.633**
- `20260802_060020_bandpower_lr_karaone_route_b_LOSO__3` (median-n thr 0.553, 3/4 clear): 0.545, **0.595**, **0.633**, **0.621**
- `20260802_060020_bandpower_lr_karaone_route_b_LOSO__4` (median-n thr 0.553, 4/4 clear): **0.561**, **0.640**, **0.640**, **0.636**
- `20260802_060020_bandpower_lr_karaone_route_b_LOSO__5` (median-n thr 0.553, 2/4 clear): 0.549, 0.542, **0.739**, **0.576**
- `20260802_060020_bandpower_lr_karaone_route_b_LOSO__6` (median-n thr 0.553, 3/4 clear): **0.576**, 0.515, **0.723**, **0.576**
- `20260802_060020_bandpower_lr_karaone_route_b_LOSO__7` (median-n thr 0.553, 2/4 clear): **0.557**, 0.508, **0.610**, 0.527
- `20260802_060021_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 3/4 clear): **0.602**, 0.511, **0.693**, **0.557**
- `20260802_060022_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 1/4 clear): 0.462, 0.458, **0.587**, 0.538
- `20260802_060023_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 3/4 clear): 0.504, **0.602**, **0.602**, **0.591**
- `20260802_060023_bandpower_lr_karaone_route_b_LOSO__2` (median-n thr 0.553, 2/4 clear): 0.534, **0.610**, **0.629**, 0.545
- `20260802_060023_bandpower_lr_karaone_route_b_LOSO__3` (median-n thr 0.553, 1/4 clear): 0.519, 0.519, **0.598**, 0.489
- `20260802_060023_bandpower_lr_karaone_route_b_LOSO__4` (median-n thr 0.553, 2/4 clear): 0.492, **0.614**, **0.568**, 0.538
- `20260802_060023_bandpower_lr_karaone_route_b_LOSO__5` (median-n thr 0.553, 0/4 clear): 0.542, 0.504, 0.534, 0.545
- `20260802_060023_bandpower_lr_karaone_route_b_LOSO__6` (median-n thr 0.553, 1/4 clear): 0.538, 0.523, **0.557**, 0.504
- `20260802_060024_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 3/4 clear): 0.485, **0.553**, **0.629**, **0.648**
- `20260802_060025_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 1/4 clear): 0.470, 0.481, 0.542, **0.617**
- `20260802_060327_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 3/4 clear): 0.508, **0.553**, **0.633**, **0.576**
- `20260802_105029_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 12/14 clear): **0.609**, **0.656**, **0.587**, **0.652**, **0.644**, 0.500, **0.621**, **0.689**, **0.788**, **0.667**, **0.795**, 0.549, **0.648**, **0.715**
- `20260802_105117_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 12/14 clear): **0.609**, **0.656**, **0.587**, **0.652**, **0.644**, 0.500, **0.621**, **0.689**, **0.788**, **0.667**, **0.795**, 0.549, **0.648**, **0.715**
- `20260802_105118_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 9/14 clear): 0.497, **0.569**, 0.511, **0.670**, **0.708**, 0.527, 0.515, **0.576**, **0.674**, **0.636**, **0.708**, 0.485, **0.625**, **0.552**
- `20260802_105118_bandpower_lr_karaone_route_b_LOSO__2` (median-n thr 0.553, 11/14 clear): 0.545, **0.592**, **0.553**, **0.667**, **0.727**, **0.621**, 0.504, **0.633**, **0.652**, **0.587**, **0.553**, 0.504, **0.621**, **0.600**
- `20260802_105119_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 12/14 clear): **0.594**, **0.576**, **0.598**, **0.784**, **0.727**, 0.530, **0.614**, **0.811**, **0.598**, **0.614**, **0.765**, 0.527, **0.614**, **0.612**
- `20260802_105119_bandpower_lr_karaone_route_b_LOSO__2` (median-n thr 0.553, 11/14 clear): **0.585**, **0.595**, 0.523, **0.606**, **0.606**, 0.508, **0.595**, **0.667**, **0.580**, **0.580**, **0.659**, 0.496, **0.553**, **0.667**
- `20260802_105119_bandpower_lr_karaone_route_b_LOSO__3` (median-n thr 0.553, 9/14 clear): **0.582**, 0.531, **0.580**, **0.689**, **0.674**, 0.527, **0.598**, 0.511, **0.780**, 0.519, **0.678**, 0.500, **0.602**, **0.676**
- `20260802_105120_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 7/14 clear): **0.667**, **0.611**, 0.511, **0.640**, **0.648**, 0.515, 0.508, 0.508, **0.602**, 0.504, 0.545, 0.492, **0.568**, **0.688**
- `20260802_105132_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 12/14 clear): **0.588**, **0.664**, **0.591**, **0.655**, **0.674**, 0.504, **0.572**, **0.712**, **0.773**, **0.644**, **0.792**, 0.538, **0.610**, **0.745**
- `20260802_105139_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 14/14 clear): **0.724**, **0.607**, **0.648**, **0.644**, **0.735**, **0.561**, **0.735**, **0.777**, **0.758**, **0.742**, **0.742**, **0.580**, **0.686**, **0.818**
- `20260802_105140_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 12/14 clear): **0.564**, **0.611**, **0.655**, **0.739**, **0.716**, 0.538, **0.674**, **0.758**, **0.750**, **0.799**, **0.686**, 0.542, **0.636**, **0.691**
- `20260802_105140_bandpower_lr_karaone_route_b_LOSO__2` (median-n thr 0.553, 13/14 clear): **0.564**, **0.622**, **0.625**, **0.674**, **0.754**, **0.602**, **0.602**, **0.708**, **0.686**, **0.693**, **0.655**, 0.542, **0.629**, **0.630**
- `20260802_105140_bandpower_lr_karaone_route_b_LOSO__3` (median-n thr 0.553, 14/14 clear): **0.588**, **0.603**, **0.572**, **0.727**, **0.693**, **0.591**, **0.674**, **0.765**, **0.629**, **0.606**, **0.735**, **0.580**, **0.670**, **0.645**
- `20260802_105141_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 13/14 clear): **0.664**, **0.634**, **0.553**, **0.678**, **0.644**, 0.523, **0.640**, **0.678**, **0.629**, **0.659**, **0.758**, **0.595**, **0.636**, **0.691**
- `20260802_105141_bandpower_lr_karaone_route_b_LOSO__2` (median-n thr 0.553, 10/14 clear): **0.661**, 0.538, **0.553**, **0.773**, **0.686**, 0.523, **0.640**, **0.591**, **0.750**, 0.538, **0.693**, 0.500, **0.652**, **0.652**
- `20260802_105141_bandpower_lr_karaone_route_b_LOSO__3` (median-n thr 0.553, 13/14 clear): **0.755**, **0.611**, **0.621**, **0.663**, **0.689**, 0.530, **0.576**, **0.572**, **0.689**, **0.568**, **0.568**, **0.572**, **0.727**, **0.776**
- `20260802_105148_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 12/14 clear): **0.636**, **0.622**, **0.572**, **0.598**, **0.686**, 0.527, **0.580**, **0.580**, **0.689**, **0.591**, **0.614**, **0.572**, **0.557**, 0.536
- `20260802_105156_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 11/14 clear): **0.582**, 0.546, **0.617**, **0.568**, **0.614**, 0.519, **0.602**, **0.674**, **0.689**, **0.682**, **0.697**, 0.527, **0.652**, **0.567**
- `20260802_105157_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 6/14 clear): 0.491, 0.454, **0.557**, 0.473, **0.667**, 0.530, 0.504, 0.542, 0.511, **0.587**, 0.515, **0.557**, **0.583**, **0.552**
- `20260802_105157_bandpower_lr_karaone_route_b_LOSO__2` (median-n thr 0.553, 8/14 clear): **0.609**, 0.489, 0.511, 0.523, **0.633**, 0.538, 0.470, **0.553**, **0.621**, **0.580**, 0.504, **0.553**, **0.640**, **0.597**
- `20260802_105158_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 8/14 clear): **0.676**, 0.550, 0.523, **0.720**, **0.644**, 0.519, 0.504, **0.708**, 0.545, **0.629**, **0.678**, 0.527, **0.576**, **0.585**
- `20260802_105158_bandpower_lr_karaone_route_b_LOSO__2` (median-n thr 0.553, 5/14 clear): **0.576**, **0.595**, 0.439, **0.621**, **0.621**, 0.515, 0.515, 0.523, 0.538, 0.530, **0.580**, 0.470, 0.500, 0.497
- `20260802_105158_bandpower_lr_karaone_route_b_LOSO__3` (median-n thr 0.553, 4/14 clear): 0.536, 0.546, 0.538, **0.576**, **0.595**, 0.534, 0.549, 0.511, **0.648**, 0.519, **0.587**, 0.504, 0.538, 0.497
- `20260802_105159_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 2/14 clear): **0.576**, 0.496, 0.545, 0.519, 0.504, 0.538, 0.443, 0.500, 0.508, 0.534, 0.489, 0.500, **0.602**, 0.542
- `20260802_105208_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 13/14 clear): **0.606**, **0.569**, **0.568**, **0.564**, **0.591**, **0.576**, **0.621**, **0.731**, **0.636**, **0.617**, **0.731**, **0.576**, 0.523, **0.627**
- `20260802_105209_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 10/14 clear): **0.555**, 0.519, **0.591**, **0.682**, **0.580**, 0.530, **0.633**, **0.731**, **0.678**, **0.659**, **0.693**, 0.496, 0.545, **0.630**
- `20260802_105209_bandpower_lr_karaone_route_b_LOSO__2` (median-n thr 0.553, 8/14 clear): 0.536, 0.473, 0.538, **0.640**, **0.572**, 0.542, **0.606**, **0.568**, **0.561**, **0.610**, **0.655**, 0.511, 0.443, **0.582**
- `20260802_105209_bandpower_lr_karaone_route_b_LOSO__3` (median-n thr 0.553, 9/14 clear): 0.521, **0.573**, 0.511, **0.648**, **0.561**, **0.587**, **0.564**, 0.534, **0.621**, 0.534, **0.595**, 0.515, **0.591**, **0.548**
- `20260802_105210_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 6/14 clear): 0.539, 0.508, 0.534, 0.508, **0.602**, 0.538, **0.572**, 0.542, **0.576**, **0.572**, **0.633**, 0.545, 0.527, **0.588**
- `20260802_105210_bandpower_lr_karaone_route_b_LOSO__2` (median-n thr 0.553, 6/14 clear): 0.485, 0.542, 0.511, **0.602**, **0.636**, 0.519, **0.553**, **0.644**, 0.538, 0.500, **0.697**, **0.553**, 0.504, 0.506
- `20260802_105210_bandpower_lr_karaone_route_b_LOSO__3` (median-n thr 0.553, 9/14 clear): **0.555**, **0.588**, **0.610**, 0.485, **0.583**, 0.515, **0.602**, **0.644**, **0.595**, 0.534, **0.606**, 0.545, **0.602**, 0.539
- `20260802_105217_bandpower_lr_karaone_route_b_LOSO` (median-n thr 0.553, 5/14 clear): **0.588**, 0.542, **0.640**, 0.545, 0.515, 0.489, 0.527, 0.515, **0.553**, **0.633**, 0.542, 0.549, **0.727**, 0.509
- `20260810_121027_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.300, 0/10 clear): 0.235, 0.237, 0.261, 0.254, 0.221, 0.227, 0.229, 0.300, 0.221, 0.254
- `20260810_125047_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.300, 2/10 clear): 0.240, 0.221, **0.339**, 0.275, 0.237, 0.296, 0.246, **0.315**, 0.250, 0.221
- `20260810_133524_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.300, 1/10 clear): 0.240, 0.212, 0.283, 0.246, 0.221, 0.236, 0.263, **0.310**, 0.242, 0.250
- `20260810_143747_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.300, 0/10 clear): 0.250, 0.250, 0.228, 0.250, 0.229, 0.255, 0.246, 0.270, 0.237, 0.258
- `20260810_152004_eegnet_inner_speech_LOSO` (median-n thr 0.300, 0/10 clear): 0.280, 0.246, 0.289, 0.233, 0.258, 0.236, 0.250, 0.250, 0.258, 0.217
- `20260810_163937_eegnet_inner_speech_LOSO` (median-n thr 0.300, 0/10 clear): 0.240, 0.275, 0.278, 0.246, 0.242, 0.213, 0.267, 0.290, 0.233, 0.246
- `20260810_182654_eegnet_inner_speech_LOSO` (median-n thr 0.300, 0/10 clear): 0.250, 0.263, 0.261, 0.233, 0.233, 0.264, 0.263, 0.285, 0.246, 0.237
- `20260810_200136_eegnet_inner_speech_LOSO` (median-n thr 0.300, 0/10 clear): 0.245, 0.250, 0.278, 0.242, 0.229, 0.213, 0.271, 0.265, 0.246, 0.225
- `20260818_145939_eegnet_inner_speech_LOSO` (median-n thr 0.325, 2/10 clear): 0.230, **0.375**, 0.180, 0.225, 0.208, 0.278, 0.233, **0.330**, 0.233, 0.200
- `20260818_151555_eegnet_inner_speech_LOSO` (median-n thr 0.325, 2/10 clear): 0.230, **0.375**, 0.180, 0.225, 0.208, 0.278, 0.233, **0.330**, 0.233, 0.200
- `20260818_162813_eegnet_inner_speech_LOSO` (median-n thr 0.325, 2/10 clear): 0.240, **0.375**, 0.180, 0.225, 0.217, 0.278, 0.233, **0.330**, 0.233, 0.200
- `20260818_180201_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.300, 10/10 clear): **0.950**, **0.921**, **0.950**, **0.988**, **0.838**, **0.829**, **0.950**, **0.885**, **0.975**, **0.908**
- `20260818_192041_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.300, 10/10 clear): **0.700**, **0.450**, **0.772**, **0.879**, **0.729**, **0.500**, **0.771**, **0.820**, **0.925**, **0.558**
- `20260818_230951_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.303, 0/10 clear): 0.268, 0.270, 0.267, 0.234, 0.246, 0.294, 0.192, 0.295, 0.244, 0.294
- `20260818_232753_eegnet_inner_speech_LOSO` (median-n thr 0.303, 0/10 clear): 0.284, 0.232, 0.283, 0.230, 0.237, 0.213, 0.208, 0.215, 0.231, 0.282
- `20260819_001225_eegnet_inner_speech_within-subject-5fold` (median-n thr 0.300, 0/10 clear): 0.225, 0.237, 0.267, 0.233, 0.279, 0.255, 0.200, 0.250, 0.279, 0.208
- `20260819_003312_eegnet_inner_speech_LOSO` (median-n thr 0.300, 1/10 clear): 0.215, 0.225, **0.311**, 0.263, 0.217, 0.241, 0.258, 0.180, 0.275, 0.254
- `20260819_050129_eegnet_karaone_within-subject-5fold` (median-n thr 0.375, 2/14 clear): 0.167, 0.271, 0.229, **0.375**, 0.229, 0.312, 0.208, 0.208, 0.188, 0.333, 0.250, **0.417**, 0.312, 0.233
- `20260819_050528_eegnet_karaone_within-subject-5fold` (median-n thr 0.144, 5/13 clear): 0.091, 0.107, 0.106, **0.144**, **0.250**, 0.121, 0.076, 0.098, 0.114, **0.189**, 0.129, **0.205**, **0.261**
- `20260819_051103_eegnet_karaone_LOSO` (median-n thr 0.144, 2/13 clear): 0.067, 0.046, 0.136, 0.061, 0.068, **0.144**, 0.083, 0.098, 0.076, 0.083, 0.098, 0.121, **0.133**
- `20260819_052650_eegnet_karaone_within-subject-5fold` (median-n thr 0.144, 4/14 clear): 0.085, 0.061, **0.220**, 0.129, 0.053, **0.167**, 0.114, 0.106, 0.121, 0.083, 0.076, 0.098, **0.152**, **0.152**
- `20260819_053918_eegnet_karaone_LOSO` (median-n thr 0.144, 1/14 clear): 0.073, 0.053, 0.106, 0.098, 0.114, 0.098, **0.152**, 0.091, 0.061, 0.106, 0.129, 0.091, 0.091, 0.091
- `20260819_080222_eegnet_karaone_within-subject-5fold` (median-n thr 0.144, 6/13 clear): 0.127, 0.130, 0.121, **0.288**, **0.295**, 0.121, 0.121, 0.083, **0.144**, 0.114, **0.174**, **0.182**, **0.218**
- `20260819_081011_eegnet_karaone_within-subject-5fold` (median-n thr 0.214, 4/13 clear): 0.171, 0.157, 0.083, **0.214**, 0.167, 0.119, **0.250**, 0.107, 0.155, 0.167, 0.179, **0.238**, **0.219**
- `20260819_081450_eegnet_karaone_within-subject-5fold` (median-n thr 0.144, 3/14 clear): 0.115, 0.076, **0.144**, 0.121, 0.106, **0.167**, 0.098, 0.098, 0.121, 0.114, 0.098, 0.106, 0.129, **0.182**
- `20260819_083257_eegnet_karaone_within-subject-5fold` (median-n thr 0.214, 0/14 clear): 0.171, 0.096, 0.119, 0.155, 0.179, 0.143, 0.155, 0.167, 0.119, 0.155, 0.095, 0.095, 0.131, 0.200
- `20260819_084343_eegnet_karaone_LOSO` (median-n thr 0.214, 1/13 clear): 0.105, 0.133, 0.167, 0.131, **0.226**, 0.143, 0.202, 0.143, 0.143, 0.155, 0.167, 0.131, 0.162
- `20260819_085742_eegnet_karaone_LOSO` (median-n thr 0.144, 3/13 clear): 0.091, 0.107, 0.091, **0.144**, 0.121, 0.098, **0.152**, 0.098, 0.091, **0.159**, 0.098, 0.121, 0.121

## Reference thresholds (exact binomial, α=0.05, one-sided)

| n | classes | exact | context |
|---|---|---|---|
| 113 | 4 | 0.327 | one held-out ds003626 subject |
| 50 | 4 | 0.380 | one held-out KaraOne subject |
| 28 | 4 | 0.429 | one session of one subject |
| 25 | 2 | 0.720 | gnaw-vs-knew, one held-out subject (S6) |
| 273 | 2 | 0.553 | one KaraOne subject, speech-vs-rest |
| 1128 | 4 | 0.272 | ds003626 pooled, one condition |
| 696 | 4 | 0.279 | KaraOne 4-class pooled |

---

*Statistics: `src/eval/stats.py`. Thresholds exact binomial (Combrisson & Jerbi 2015). Group test: one-sided Wilcoxon signed-rank across subjects. CI: BCa bootstrap on the mean, 10,000 resamples (Efron 1987).*
