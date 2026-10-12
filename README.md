# Scalp-EEG speech decoding: positive controls, detection floors and cross-subject transfer

Code and run records for two companion papers:

- **A1.** *How large an effect would we have seen? Positive controls, detection floors and dataset pitfalls in scalp-EEG speech decoding.*
- **A2.** *Cross-subject decoding of imagined speech from scalp EEG: a leakage-controlled evaluation on three public corpora.*

Blessing Isoyiza Adeika and Onyema Osuagwu, Morgan State University.

Both papers analyze three public corpora with the same code: **ds003626** ("Thinking out loud", Nieto *et al.* 2022), **KaraOne** (Zhao and Rudzicz 2015) and **Track 3 of the 2020 International BCI Competition** (Jeong *et al.* 2022). The corpora are never pooled. Every protocol, decoder and statistic is run on each corpus separately.

## What is here

| folder | contents |
|---|---|
| `src/` | data loaders, the evaluation protocol (`src/eval/protocols.py`, the only place a train/validation/test split is created), statistics (`src/eval/stats.py`), shuffle-label controls, decoders, channel and ROI definitions, effect injection |
| `scripts/` | every analysis behind the two papers, plus the report and figure generators |
| `tests/` | unit and regression tests (`pytest`), including the leakage assertions and the dataset-pitfall regressions |
| `configs/` | task definitions (`configs/tasks.py`) |
| `result_logs/` | the append-only run records (`runs/*.json`) and the generated result reports (`*.md`, `*_cells.json`) |
| `docs/DATASETS.md` | verified facts about each corpus, including the pitfalls the papers describe |

Each run record carries:
- the git commit, the SHA-256 of the input cache and the random seed;
- the per-fold split hashes and per-participant results;
- the model configuration, the thread count and the device.

The run identifiers quoted in the papers' supplementary tables are file names in `result_logs/runs/`.

## Setup

Python 3.10.13 (see `.python-version`). The analyses ran on CPU.

```bash
python -m venv .venv_eeg
.venv_eeg/Scripts/activate        # Windows; on Linux or macOS: source .venv_eeg/bin/activate
pip install -r requirements.txt
python -m pytest -q               # some tests need the data caches and skip or fail without them
```

Set `OMP_NUM_THREADS=4` for every run. The thread count alone changes accuracy by about 0.002 through floating-point reduction order, and every run in `result_logs/` used 4.

## Data

Nothing is redistributed. Download each corpus from its source, place it where the loaders expect it, then build the caches; caches are written to `~/eeg_cache/`.

| corpus | source | expected location |
|---|---|---|
| ds003626, version 2.1.2 | OpenNeuro, doi:10.18112/openneuro.ds003626.v2.1.2 (e.g. `aws s3 sync --no-sign-request s3://openneuro.org/ds003626 data/raw/inner_speech/`) | `data/raw/inner_speech/` (the derivatives are used) |
| KaraOne | http://www.cs.toronto.edu/~complingweb/data/karaOne/karaOne.html | `data/raw/karaone/`, then converted to BIDS in `data/bids/karaone/` by `src/dataio/karaone_to_bids.py` |
| 2020 BCI Competition, Track 3 | the competition organizers (Jeong *et al.* 2022) | `data/raw/bcic2020_3/` |

Caches are built with `scripts/build_cache.py` (see `--help`), and with the dedicated builders named below. Read `docs/DATASETS.md` before using any of the corpora, for three reasons:
- **ds003626:** the condition codes are `0 = pronounced, 1 = inner, 2 = visualized`, not the intuitive reading.
- **ds003626:** the class encoding changed between releases 1.0.0 and 2.1.2.
- **KaraOne:** the segment annotated as "speaking" before imagery is not speech.

## Rules every analysis follows

1. **Split integrity is asserted, not assumed.**
   - Every trial carries an identifier: dataset, subject, session, trial index and condition.
   - `assert_split_valid` halts a run if any trial is in more than one set, or if a test subject appears in training under leave-one-subject-out (LOSO).
2. **No selection uses test data.** Early stopping, model selection and every threshold are fitted on training data only.
3. **Every reported number carries its statistics:**
   - an exact binomial per-participant threshold;
   - the number of participants at or above it;
   - a one-sided Wilcoxon test across participants;
   - a bootstrap 95% confidence interval.
4. **A positive result is quoted only after a shuffle-label control.** Labels are permuted within participant, and the identical pipeline is re-run (`src/eval/shuffle_control.py`). The control is judged by the null's mean against chance. Long EEGNet controls checkpoint after every draw and resume on relaunch.

## Where each result comes from

Every `result_logs/*.md` report names the script that generated it in its first lines.

### Paper A1

| section | analysis | scripts | records |
|---|---|---|---|
| 4.1 | ds003626 condition codes, release encoding, condition collinear with time | `src/dataio/inner_speech_derivatives_loader.py` (`normalize_class_codes`), `scripts/gate_temporal_control.py`, `tests/test_class_codes.py`, `tests/test_cache.py` | `result_logs/gate_phase0.md`, `result_logs/label_corrections.json` |
| 4.2 | KaraOne pre-imagery interval and its annotation | `scripts/karaone_segment_diagnostic.py`, `scripts/build_karaone_preimagery_cache.py` (`--verify` reproduces the old export exactly; `tests/test_preimagery_cache.py`) | `result_logs/karaone_segment_diagnostic.md` |
| 4.3 | ds003626 overt-speech artifact controls (EEGNet, `F1=16, D=4`, 50-draw shuffle controls) | `scripts/c8_overt_validation.py`, `scripts/merge_c8_cells.py --n50`, `scripts/make_c8_report.py` | `result_logs/c8_cells_F16D4_n50.json` |
| 4.3 | KaraOne pre-imagery artifact battery | `scripts/s17_spoken_validation.py --source preimagery`, `scripts/run_preimagery_battery.ps1`, `scripts/make_s17_report.py` | `result_logs/s17_preimagery_cells_*.json` |
| 4.3 | competition corpus band profile | `scripts/bcic2020_bandpower.py` | `result_logs/s18_bcic2020_validation.md` |
| 4.4 | non-cortical channels inside the common average reference | `src/preprocessing/channels.py` (`select_channels`), `scripts/train.py` | `result_logs/route_b_channel_audit.md` |
| 4.5 | detection floor for an injected 8–30 Hz desynchronization | `scripts/synthetic_floor.py`, `scripts/make_synthetic_floor_report.py`, `src/synthetic/` | `result_logs/synthetic_floor.md` |
| 4.6 | detection floors across effect types and corpora | `scripts/synthetic_floor_reference.py`, `scripts/make_floor_grid_report.py` | `result_logs/phase2_floor_grid.md` |
| 4.7 | validation of the phase features | `scripts/connectivity_decoding.py`, `scripts/make_s15_report.py`, `src/preprocessing/connectivity.py` | `result_logs/s15_connectivity.md` |
| figures | figures 1–4 | `scripts/make_paper_a_figures_v2.py` | |

### Paper A2

| section | analysis | scripts | records |
|---|---|---|---|
| 4.1 | content decoding, all corpora and protocols | `scripts/train.py`, `scripts/bandpower_real.py`, `scripts/restat_existing.py` | `result_logs/summary_v2.md` |
| 4.2 | competition corpus: pairwise separability and the syllable-count control | `scripts/pairwise_battery.py`, `scripts/per_word_report.py`, `scripts/bcic_syllable_control.py` | `result_logs/pairwise_battery.md`, `result_logs/per_word_cells.json`, `result_logs/bcic_syllable_control.md` |
| 4.3 | Euclidean and Riemannian alignment | `scripts/alignment_ablation.py`, `src/preprocessing/alignment.py` | `result_logs/s3_alignment.md` |
| 4.4 | pair transfer and representational similarity | `scripts/transfer_matrix.py`, `scripts/make_transfer_report.py` | `result_logs/transfer_matrix.md` |
| 4.5 | imagery versus rest and the pre-imagery interval | `scripts/build_route_b_timeshift_cache.py`, `scripts/build_karaone_engagement_cache.py`, `scripts/karaone_engagement_control.py` | `result_logs/karaone_engagement_control.md` |
| 4.6 | explanations for the within-subject ceiling | `scripts/losso_ceiling.py`, `scripts/representation_ladder.py`, `scripts/riemann_rebuild.py`, `scripts/sliding_window.py`, `scripts/multicondition_training.py`; ShallowFBCSPNet and EEG Conformer through `scripts/train.py` | `result_logs/s5_session_leakage.md`, `result_logs/representation_ladder.md`, `result_logs/riemann_rebuild.md`, `result_logs/sliding_window.md` |
| 4.7 | phonological contrasts with prompts held out | `scripts/prompt_holdout.py`, `scripts/contrast_battery.py` | `result_logs/contrast_battery.md` |
| 4.8 | phase, connectivity and coupling features | `scripts/connectivity_decoding.py` | `result_logs/s15_connectivity.md` |
| figures | figures 1–5 | `scripts/make_paper_a_figures_v2.py` | |

## Citation

If you use this code, please cite the two papers (the arXiv identifiers will be added here) and this repository. See `CITATION.cff`.

## Licence

MIT; see `LICENSE`. The datasets keep their own licences.
