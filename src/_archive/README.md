# src/_archive — DEAD MODULES. DO NOT IMPORT ANYTHING IN THIS DIRECTORY.

Quarantined 2026-07-30 in stage S0-PRE-B. Moved, never deleted. It was verified before
the move that no live file imports any of these; the only importers are other archived
files.

These were **not** renamed to keep their old import paths working. `src.dataio.events`,
`src.dataio.loaders`, `src.dataio.bids_convert`, `src.dataio.inner_speech_loader`, and
`src.preprocessing.pipeline` no longer resolve. Anything still importing them is itself
dead code.

| module | why archived |
|---|---|
| `inner_speech_loader.py` | Loads ds003626 from the **raw BDFs**, which are truncated — files range 0.5 MB–660 MB where all should be ~650 MB, `sub-06 ses-01` holds 1 second of EEG, and epoching recovers only ~32% of trials while silently dropping three subjects. Superseded by `src/dataio/inner_speech_derivatives_loader.py`, which reads the intact pre-epoched derivatives. **Also still contains the pre-S0-PRE-A inverted `CONDITION_NAMES = {0: "inner", 1: "pronounced", ...}`** — deliberately left as-is, because correcting dead code invites someone to trust it. The correct mapping is 0=pronounced, 1=inner, 2=visualized. |
| `bids_convert.py` | One-off BIDS conversion, already run. Superseded by `src/dataio/karaone_to_bids.py` for KaraOne. |
| `events.py` | Early event-parsing helpers, replaced by the derivatives loader reading `events.dat` directly (row *i* of `events.dat` corresponds to epoch *i*, so no onset alignment is needed). |
| `loaders.py` | Generic loader dispatch from before the per-dataset loaders existed. |
| `pipeline.py` | Old preprocessing pipeline driven by `configs/preprocess.yaml`. Preprocessing now happens in `scripts/build_cache.py` at cache-build time. Its config file is additionally iCloud-evicted and unreadable — see `docs/ICLOUD_DATALESS.md`. |

`src/preprocessing/` was left in place (empty) rather than removed: stages S3 and S4 add
`alignment.py` and `normalize.py` there.
