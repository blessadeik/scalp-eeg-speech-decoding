#!/usr/bin/env python3
"""
One-time preprocessing cache builder.

Reads the raw/derivative data (which lives in iCloud and is slow to touch),
applies preprocessing + windowing, and writes a compact local .npz cache
OUTSIDE iCloud. After this runs, training reads only the cache — no iCloud in
the training loop.

Cache location: ~/eeg_cache/   (override with --cache_dir)

Layout
------
    ~/eeg_cache/<key>/sub-<id>.npz      one file per subject (resumable)
    ~/eeg_cache/<key>/manifest.json     config + provenance

`<key>` encodes the full preprocessing config, so different windows (e.g. the
action vs cue control) cache side by side without clobbering each other.

Per-subject files mean an interrupted run resumes where it left off — important
because the first pass pulls several GB down from iCloud.

Size
----
Inner Speech, inner only, action window, 128 Hz:
    1128 trials x 128 ch x 320 samples x float32  ~=  185 MB

Usage
-----
    # Inner Speech, inner speech only, action interval (the main condition)
    python scripts/build_cache.py --dataset inner_speech --window action

    # the cue-window CONTROL
    python scripts/build_cache.py --dataset inner_speech --window cue

    # cross-paradigm: inner + pronounced
    python scripts/build_cache.py --dataset inner_speech --window action --conditions 0,1

    # KaraOne imagined words, full 5 s thinking interval
    python scripts/build_cache.py --dataset karaone --tmin 0.0 --tmax 5.0

    # check what's cached
    python scripts/build_cache.py --list
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import pickle
import sys
import time
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CACHE = Path.home() / "eeg_cache"


# ── cache key ────────────────────────────────────────────────────────────────

def make_key(args) -> str:
    """A directory name that uniquely encodes the preprocessing config."""
    if args.dataset == "bcic2020":
        return (f"bcic2020_imagined5"
                f"_{args.sfreq}hz_{args.l_freq}-{args.h_freq}")
    if args.dataset == "inner_speech":
        conds = args.conditions.replace(",", "")
        return (f"inner_speech_c{conds}_{args.window}"
                f"_{args.sfreq}hz_{args.l_freq}-{args.h_freq}")
    else:
        conds = args.conditions.replace(",", "-")
        return (f"karaone_{conds}_{args.label_set}"
                f"_t{args.tmin}-{args.tmax}_{args.sfreq}hz_{args.l_freq}-{args.h_freq}")


# ── builders ─────────────────────────────────────────────────────────────────

def build_inner_speech(args, out_dir: Path) -> dict:
    from src.dataio.inner_speech_derivatives_loader import (
        load_inner_speech_session, WINDOWS, CLASS_NAMES, CONDITION_NAMES,
        DEFAULT_DERIV,
    )
    import mne
    mne.set_log_level("ERROR")

    deriv = Path(args.root) if args.root else DEFAULT_DERIV
    conditions = [int(c) for c in args.conditions.split(",")]
    subjects = sorted(p.name for p in deriv.glob("sub-*") if p.is_dir())

    stats = {"subjects": {}, "n_trials": 0}
    for sub in subjects:
        out_f = out_dir / f"{sub}.npz"
        if out_f.exists() and not args.force:
            d = np.load(out_f)
            stats["subjects"][sub] = int(d["y"].shape[0])
            stats["n_trials"] += int(d["y"].shape[0])
            print(f"  {sub}: cached ({d['y'].shape[0]} trials) — skipping")
            continue

        t0 = time.time()
        sessions = sorted(p.name for p in (deriv / sub).glob("ses-*") if p.is_dir())
        Xs, ys, sess_ids = [], [], []
        for ses in sessions:
            ep = load_inner_speech_session(
                deriv, sub, ses, conditions=conditions, window=args.window,
                sfreq_target=args.sfreq, l_freq=args.l_freq, h_freq=args.h_freq,
                verbose=False,
            )
            if ep is None:
                continue
            Xs.append(ep.get_data().astype(np.float32))
            ys.append(ep.events[:, 2].astype(np.int64))
            sess_ids.append(np.full(len(ep), int(ses.replace("ses-", "")), dtype=np.int64))

        if not Xs:
            print(f"  {sub}: no usable sessions")
            continue

        X = np.concatenate(Xs); y = np.concatenate(ys); s = np.concatenate(sess_ids)
        np.savez_compressed(out_f, X=X, y=y, session=s)
        stats["subjects"][sub] = int(len(y))
        stats["n_trials"] += int(len(y))
        mb = out_f.stat().st_size / 1e6
        print(f"  {sub}: {X.shape} -> {mb:.0f} MB  ({time.time()-t0:.0f}s)")

    tmin, tmax = WINDOWS[args.window] if isinstance(args.window, str) else args.window
    stats["class_names"] = {f"{CONDITION_NAMES[c]}/{CLASS_NAMES[k]}": c * 10 + k
                            for c in conditions for k in (1, 2, 3, 4)}
    stats["window_sec"] = [tmin, tmax]
    return stats


def build_karaone(args, out_dir: Path) -> dict:
    from src.dataio.karaone_loader import load_karaone_subject
    import mne
    mne.set_log_level("ERROR")

    root = Path(args.root) if args.root else PROJECT_ROOT / "data" / "bids" / "karaone"
    conditions = [c.strip() for c in args.conditions.split(",")]
    subjects = sorted(p.name.replace("sub-", "") for p in root.glob("sub-*") if p.is_dir())

    stats = {"subjects": {}, "n_trials": 0}
    for sub in subjects:
        out_f = out_dir / f"sub-{sub}.npz"
        if out_f.exists() and not args.force:
            d = np.load(out_f)
            stats["subjects"][sub] = int(d["y"].shape[0])
            stats["n_trials"] += int(d["y"].shape[0])
            print(f"  sub-{sub}: cached ({d['y'].shape[0]} trials) — skipping")
            continue

        t0 = time.time()
        ep = load_karaone_subject(
            root, sub, conditions=conditions, label_set=args.label_set,
            sfreq_target=args.sfreq, l_freq=args.l_freq, h_freq=args.h_freq,
            notch=args.notch, reref=args.reref, tmin=args.tmin, tmax=args.tmax,
            verbose=False,
        )
        if ep is None:
            print(f"  sub-{sub}: no usable data")
            continue

        X = ep.get_data().astype(np.float32)
        y = ep.events[:, 2].astype(np.int64)
        np.savez_compressed(out_f, X=X, y=y, session=np.zeros(len(y), dtype=np.int64))
        stats["subjects"][sub] = int(len(y))
        stats["n_trials"] += int(len(y))
        stats.setdefault("class_names", {k: int(v) for k, v in ep.event_id.items()})
        mb = out_f.stat().st_size / 1e6
        print(f"  sub-{sub}: {X.shape} -> {mb:.0f} MB  ({time.time()-t0:.0f}s)")

    stats["window_sec"] = [args.tmin, args.tmax]
    return stats


def build_bcic2020(args, out_dir: Path) -> dict:
    """
    BCI Competition 2020 Track 3 — 15 subjects, 5 imagined phrases.

    One .npz per subject, the three competition runs concatenated. The runs are
    the competition's train/val/test split, which is NOT this project's split:
    `src/eval/protocols.py` owns splitting, and a fixed competition partition
    would neither give LOSO nor keep a subject's trials groupable. The run index
    is kept in the `session` array so leave-one-run-out remains available as a
    within-subject drift control (the runs are separate recordings).

    Band-limiting is PER TRIAL. See src/dataio/bcic2020_loader.py: this
    dataset's "continuous" recording is concatenated epochs with no inter-trial
    signal, so filtering before cutting would mix each trial with its neighbour
    and neighbours land in different folds under within_subject k-fold.
    """
    from src.dataio.bcic2020_loader import CLASS_CODES, list_runs, load_bcic_run

    root = Path(args.root) if args.root else PROJECT_ROOT / "data" / "raw" / "bcic2020_3"
    runs = list_runs(root)
    if not runs:
        raise SystemExit(f"no BCIC2020-3 runs under {root}")
    subjects = sorted({s for s, _ in runs})

    stats = {"subjects": {}, "n_trials": 0}
    for sub in subjects:
        out_f = out_dir / f"sub-{sub}.npz"
        if out_f.exists() and not args.force:
            d = np.load(out_f)
            stats["subjects"][sub] = int(d["y"].shape[0])
            stats["n_trials"] += int(d["y"].shape[0])
            print(f"  sub-{sub}: cached ({d['y'].shape[0]} trials) — skipping")
            continue

        t0 = time.time()
        Xs, ys, sess = [], [], []
        for s, run in [r for r in runs if r[0] == sub]:
            r = load_bcic_run(root, s, run, l_freq=args.l_freq,
                              h_freq=args.h_freq, sfreq_target=args.sfreq,
                              reref=args.reref, filter_mode="per_trial")
            Xs.append(r.X); ys.append(r.y)
            sess.append(np.full(len(r.y), int(run), dtype=np.int64))
        X = np.concatenate(Xs); y = np.concatenate(ys)
        s_arr = np.concatenate(sess)
        np.savez_compressed(out_f, X=X, y=y, session=s_arr)
        stats["subjects"][sub] = int(len(y))
        stats["n_trials"] += int(len(y))
        print(f"  sub-{sub}: {X.shape} -> {out_f.stat().st_size / 1e6:.0f} MB  "
              f"({time.time() - t0:.0f}s)")

    stats["class_names"] = dict(CLASS_CODES)
    stats["window_sec"] = [0.0, 3.10546875]
    stats["filter_mode"] = "per_trial"
    return stats


# ── provenance: cache SHA256 ─────────────────────────────────────────────────

def _file_fingerprint(files: List[Path]) -> Dict[str, List[int]]:
    return {f.name: [f.stat().st_size, f.stat().st_mtime_ns] for f in files}


def cache_sha256(key: str, cache_dir: Path = DEFAULT_CACHE) -> str:
    """
    SHA256 over the subject .npz files, in sorted-name order.

    Hashing ~1 GB on every load would be absurd, so the digest is memoised in
    the manifest alongside the (size, mtime) fingerprint it was computed from.
    If a file changes, the fingerprint stops matching and the digest is
    recomputed — a silently drifted cache cannot keep quoting a stale hash,
    which is the whole point of recording it (S2B gate 2).
    """
    d = Path(cache_dir) / key
    files = sorted(d.glob("sub*.npz"))
    if not files:
        raise FileNotFoundError(f"Cache dir {d} has no subject files.")
    man_p = d / "manifest.json"
    manifest = json.loads(man_p.read_text()) if man_p.exists() else {}

    fp = _file_fingerprint(files)
    if manifest.get("cache_sha256") and manifest.get("cache_sha256_inputs") == fp:
        return manifest["cache_sha256"]

    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
    digest = h.hexdigest()

    manifest["cache_sha256"] = digest
    manifest["cache_sha256_inputs"] = fp
    man_p.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return digest


# ── per-trial metadata sidecar ───────────────────────────────────────────────
# session, trial_index, prompt and emg_flag are all recoverable WITHOUT touching
# the raw tree except for the EMG flags, which live in the derivatives'
# report.pkl. Rather than have every load walk the derivatives, the join is done
# once and memoised beside the cache.
#
# The join is ASSERTED, not assumed. build_trial_meta reconstructs each
# session's (condition, class, session) sequence from events.dat and requires it
# to match the cached `y` and `session` arrays ELEMENTWISE. That equality is the
# proof that report.pkl's trial indices — which are indices into the authors'
# 200-epoch trial order — address the rows we think they do. Verified across all
# 30 sessions and all three ds003626 caches on 2026-07-31: exact match, and a
# flag census of 115 (0 pronounced / 72 inner / 43 visualized) reproducing
# docs/S0_PRE_A_VERDICT.md.

META_FILE = "trial_meta.npz"


def _ds003626_meta(manifest: dict, files: List[Path], deriv_root: Path):
    """Reconstruct trial_index / emg_flag for ds003626 and prove the join."""
    conditions = [int(c) for c in str(manifest["config"]["conditions"]).split(",")]
    trial_index, emg_flag, checked = [], [], 0

    for f in files:
        sub = f.stem
        z = np.load(f)
        y_cache, s_cache = z["y"], z["session"]
        y_exp, s_exp, ti, fl = [], [], [], []

        sessions = sorted(p.name for p in (deriv_root / sub).glob("ses-*") if p.is_dir())
        if not sessions:
            raise FileNotFoundError(
                f"No derivative sessions for {sub} under {deriv_root}. The EMG "
                f"join cannot be proved without events.dat; refusing to guess "
                f"an alignment.")
        for ses in sessions:
            ev_p = deriv_root / sub / ses / f"{sub}_{ses}_events.dat"
            rep_p = deriv_root / sub / ses / f"{sub}_{ses}_report.pkl"
            with open(ev_p, "rb") as fh:
                ev = np.asarray(pickle.load(fh))
            # Same normalisation the loader applies, for the same reason: this
            # join must reproduce the cache's trial order exactly, so it has to
            # read the class column the way the cache builder did.
            from src.dataio.inner_speech_derivatives_loader import (
                normalize_class_codes)
            cls, cond = normalize_class_codes(ev[:, 1]), ev[:, 2].astype(int)
            rows = np.flatnonzero(np.isin(cond, conditions) & np.isin(cls, (1, 2, 3, 4)))

            with open(rep_p, "rb") as fh:
                report = pickle.load(fh)
            flagged = set(np.asarray(report.get("EMG_trials", [])).astype(int).tolist())

            y_exp.append(cond[rows] * 10 + cls[rows])
            s_exp.append(np.full(rows.size, int(ses.replace("ses-", "")), dtype=np.int64))
            ti.append(rows.astype(np.int64))
            fl.append(np.array([1 if int(r) in flagged else 0 for r in rows], dtype=np.int8))

        y_exp = np.concatenate(y_exp); s_exp = np.concatenate(s_exp)
        if y_exp.shape != y_cache.shape or not (y_exp == y_cache).all() \
                or not (s_exp == s_cache).all():
            raise AssertionError(
                f"{sub}: the cache's trial order does not match events.dat "
                f"({y_cache.shape[0]} cached rows vs {y_exp.shape[0]} source "
                f"rows). The EMG-flag join is therefore unproven and this "
                f"cache must be rebuilt rather than annotated.")
        trial_index.append(np.concatenate(ti))
        emg_flag.append(np.concatenate(fl))
        checked += len(y_cache)

    return (np.concatenate(trial_index), np.concatenate(emg_flag), checked)


def ensure_trial_meta(key: str, cache_dir: Path = DEFAULT_CACHE,
                      deriv_root: Optional[Path] = None,
                      force: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (trial_index, emg_flag) for the whole cache, building the sidecar
    once if it is absent.

    trial_index is the trial's position in the SOURCE recording — the
    events.dat row for ds003626, the row within the subject for KaraOne — not
    its row in the loaded array. It has to be source-anchored or `uid` changes
    whenever a cache is rebuilt with different conditions selected.

    emg_flag: 1 flagged by the authors' EMG control, 0 not flagged, -1 no such
    record exists for this dataset. KaraOne gets -1, not 0: recording 0 would
    assert cleanliness the dataset never established. The ds003626 PRONOUNCED
    condition legitimately gets 0 everywhere because the authors excluded it
    from the control by name — that means unmeasured, not clean, and is why the
    0.342 overt result still needs the S2 C8 validation.
    """
    d = Path(cache_dir) / key
    meta_p = d / META_FILE
    files = sorted(d.glob("sub*.npz"))
    if not files:
        raise FileNotFoundError(f"Cache dir {d} has no subject files.")

    if meta_p.exists() and not force:
        z = np.load(meta_p)
        n = sum(int(np.load(f)["y"].shape[0]) for f in files)
        if int(z["trial_index"].shape[0]) == n:
            return z["trial_index"], z["emg_flag"]
        warnings.warn(f"{meta_p} is stale ({z['trial_index'].shape[0]} rows vs "
                      f"{n} cached) — rebuilding")

    manifest = json.loads((d / "manifest.json").read_text())
    if manifest.get("dataset") == "inner_speech" or key.startswith("inner_speech"):
        from src.dataio.inner_speech_derivatives_loader import DEFAULT_DERIV
        root = Path(deriv_root) if deriv_root else DEFAULT_DERIV
        trial_index, emg_flag, n = _ds003626_meta(manifest, files, root)
        print(f"  trial_meta[{key}]: join proved on {n} trials, "
              f"{int((emg_flag == 1).sum())} EMG-flagged")
    else:
        # KaraOne caches are one session per subject and carry no EMG record.
        parts_ti, parts_fl = [], []
        for f in files:
            n = int(np.load(f)["y"].shape[0])
            parts_ti.append(np.arange(n, dtype=np.int64))
            parts_fl.append(np.full(n, -1, dtype=np.int8))
        trial_index = np.concatenate(parts_ti)
        emg_flag = np.concatenate(parts_fl)

    np.savez_compressed(meta_p, trial_index=trial_index, emg_flag=emg_flag)
    return trial_index, emg_flag


# ── cache reader (used by training scripts) ──────────────────────────────────

@dataclass(frozen=True)
class CacheBundle:
    """
    Everything a trainer needs from a cache, with the trial identities attached.

    `trials[i]` describes row i of `X`/`y`/`groups`. Keeping them aligned by
    construction is what lets protocols.py speak in TrialIndex while trainers
    still slice numpy arrays by position.
    """
    key: str
    X: Optional[np.ndarray]           # None when loaded with load_X=False
    y: np.ndarray                     # original event codes, as stored
    groups: np.ndarray                # subject index, for LOSO / GroupShuffleSplit
    trials: Tuple                     # tuple[TrialIndex, ...], one per row
    subject_order: List[str]
    manifest: dict
    cache_sha256: str

    def __len__(self) -> int:
        return int(self.y.shape[0])


def _window_label(manifest: dict) -> str:
    """
    The analysis window, named where a name exists.

    Only ds003626 has named windows. The KaraOne builders share the same
    argument parser, so their manifests carry an inert `window: "action"` left
    at its default — reading it would label a 0-5 s KaraOne epoch as the
    ds003626 1.0-3.5 s action window. Hence the dataset check.
    """
    cfg = manifest.get("config", {}) or {}
    named = cfg.get("window")
    if manifest.get("dataset") == "inner_speech" and isinstance(named, str) \
            and named in ("action", "cue", "full", "early"):
        return named
    lo, hi = (manifest.get("window_sec") or ["", ""])[:2]
    return f"{lo}-{hi}"


def load_cache(key: str, cache_dir: Path = DEFAULT_CACHE, *,
               load_X: bool = True, drop_emg_flagged: bool = False) -> CacheBundle:
    """
    Load a built cache, with a TrialIndex per row.

    Parameters
    ----------
    load_X : skip decompressing the signal arrays. The .npz stores each array
        separately, so an index-only load is a few hundred kilobytes instead of
        ~185 MB — worth it for tests, split enumeration and anything that only
        needs the trial identities.
    drop_emg_flagged : drop the trials the dataset authors' EMG control
        rejected but never actually removed from eeg-epo.fif. Defaults to False
        HERE so that loading a cache never silently changes what a historical
        run trained on; the trainers default it to True, which is the honest
        setting for new work. Raises rather than guessing if the flags are
        unknown for a dataset that has them.
    """
    from src.dataio.inventory import dataset_kind_for_cache, decode_event_code
    from src.eval.protocols import TrialIndex

    d = Path(cache_dir) / key
    man_p = d / "manifest.json"
    if not man_p.exists():
        raise FileNotFoundError(
            f"No cache at {d}. Build it with:\n"
            f"  python scripts/build_cache.py --dataset ... (see --help)"
        )
    manifest = json.loads(man_p.read_text())

    files = sorted(d.glob("sub*.npz"))
    if not files:
        raise FileNotFoundError(f"Cache dir {d} has no subject files.")

    Xs, ys, ss, gs, subs = [], [], [], [], []
    for i, f in enumerate(files):
        z = np.load(f)
        ys.append(z["y"])
        ss.append(z["session"])
        gs.append(np.full(z["y"].shape[0], i, dtype=np.int64))
        subs.append(f.stem)
        if load_X:
            Xs.append(z["X"])

    y = np.concatenate(ys)
    session = np.concatenate(ss)
    groups = np.concatenate(gs)
    X = np.concatenate(Xs) if load_X else None

    trial_index, emg_flag = ensure_trial_meta(key, cache_dir)
    kind = dataset_kind_for_cache(key, manifest)
    dataset = {"ds003626": "ds003626", "karaone_prompts": "karaone",
               "karaone_route_b": "karaone_route_b",
               "bcic2020": "bcic2020"}[kind]
    window = _window_label(manifest)

    trials = []
    for row in range(len(y)):
        condition, prompt = decode_event_code(int(y[row]), kind)
        trials.append(TrialIndex(
            dataset=dataset,
            subject=subs[int(groups[row])],
            session=str(int(session[row])),
            trial_index=int(trial_index[row]),
            condition=condition,
            prompt=prompt,
            label=int(y[row]),
            window=window,
            emg_flag=int(emg_flag[row]),
            row=row,
        ))

    if drop_emg_flagged:
        if kind == "ds003626" and (emg_flag < 0).any():
            raise RuntimeError(
                f"{key}: EMG flags are unknown for some trials, so "
                f"drop_emg_flagged cannot be honoured. Rebuild the sidecar "
                f"with ensure_trial_meta(..., force=True).")
        keep = np.flatnonzero(emg_flag != 1)
        if len(keep) != len(y):
            y, session, groups = y[keep], session[keep], groups[keep]
            if X is not None:
                X = X[keep]
            trials = [t for i, t in enumerate(trials) if emg_flag[i] != 1]
            # `row` must address the arrays as they now stand, not as loaded.
            trials = [dataclasses.replace(t, row=i) for i, t in enumerate(trials)]

    manifest["subject_order"] = subs
    return CacheBundle(
        key=key, X=X, y=y, groups=groups, trials=tuple(trials),
        subject_order=subs, manifest=manifest,
        cache_sha256=cache_sha256(key, cache_dir),
    )


def list_caches(cache_dir: Path = DEFAULT_CACHE) -> None:
    cache_dir = Path(cache_dir)
    if not cache_dir.exists():
        print(f"No cache directory at {cache_dir}")
        return
    keys = sorted(p for p in cache_dir.iterdir() if p.is_dir())
    if not keys:
        print(f"Cache dir {cache_dir} is empty.")
        return
    print(f"{'KEY':<58}{'SUBJ':>6}{'TRIALS':>8}{'SIZE':>9}")
    for k in keys:
        man = k / "manifest.json"
        n_sub = len(list(k.glob("sub*.npz")))
        size = sum(f.stat().st_size for f in k.glob("*.npz")) / 1e6
        n_tr = json.loads(man.read_text()).get("n_trials", "?") if man.exists() else "?"
        print(f"{k.name:<58}{n_sub:>6}{n_tr:>8}{size:>8.0f}M")


# ── main ─────────────────────────────────────────────────────────────────────

def main(args):
    cache_dir = Path(args.cache_dir).expanduser()
    if args.list:
        list_caches(cache_dir)
        return

    key = make_key(args)
    out_dir = cache_dir / key
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building cache: {key}")
    print(f"  -> {out_dir}")
    print(f"  (first run pulls data from iCloud — expect this to be slow once)\n")

    t0 = time.time()
    if args.dataset == "inner_speech":
        stats = build_inner_speech(args, out_dir)
    elif args.dataset == "bcic2020":
        stats = build_bcic2020(args, out_dir)
    else:
        stats = build_karaone(args, out_dir)

    manifest = {
        "key": key,
        "dataset": args.dataset,
        "built": datetime.now().isoformat(timespec="seconds"),
        "config": vars(args),
        **stats,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    total_mb = sum(f.stat().st_size for f in out_dir.glob("*.npz")) / 1e6
    print(f"\n{'='*60}")
    print(f"  cache:   {key}")
    print(f"  subjects:{len(stats['subjects'])}   trials: {stats['n_trials']}")
    print(f"  size:    {total_mb:.0f} MB")
    print(f"  elapsed: {time.time()-t0:.0f}s")
    print(f"{'='*60}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="inner_speech",
                    choices=["inner_speech", "karaone", "bcic2020"])
    ap.add_argument("--cache_dir", default=str(DEFAULT_CACHE))
    ap.add_argument("--root", default="", help="data root (auto if empty)")
    ap.add_argument("--force", action="store_true", help="rebuild even if cached")
    ap.add_argument("--list", action="store_true", help="list existing caches and exit")
    # Inner Speech
    ap.add_argument("--window", default="action",
                    choices=["action", "cue", "full", "early"],
                    help="Inner Speech analysis window (action=1.0-3.5s, cue=0-0.5s CONTROL)")
    ap.add_argument("--conditions", default="0",
                    help="inner_speech: '0'=PRONOUNCED,'1'=INNER,'2'=visualized "
                         "(comma-sep; S0-PRE-A verdict, NOT the intuitive order); "
                         "karaone: 'imagined'/'spoken'")
    # KaraOne
    ap.add_argument("--label_set", default="words", choices=["words", "phonemes", "all"])
    ap.add_argument("--tmin", type=float, default=0.0)
    ap.add_argument("--tmax", type=float, default=5.0)
    ap.add_argument("--notch", type=float, default=60.0)
    ap.add_argument("--reref", default="CAR")
    # shared preprocessing
    ap.add_argument("--sfreq", type=float, default=128.0)
    ap.add_argument("--l_freq", type=float, default=1.0)
    ap.add_argument("--h_freq", type=float, default=45.0)
    args = ap.parse_args()

    if args.dataset == "karaone" and args.conditions == "0":
        args.conditions = "imagined"   # sensible default per dataset

    main(args)
