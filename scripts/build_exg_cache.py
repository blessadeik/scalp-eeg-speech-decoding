#!/usr/bin/env python3
"""
Build an EXG-channel cache aligned trial-for-trial with an existing EEG cache.

Why
---
S2 control C8b(iii) asks for a decoder trained on the 8 EXG electrodes alone.
ds003626 ships those in a separate `*_exg-epo.fif`, so they are absent from
every EEG cache we have (all 128 channels there are scalp EEG). This script
builds the missing half.

The EXG epochs get EXACTLY the preprocessing the EEG cache got — band-pass
1-45 Hz on the full 4.5 s epoch, resample to 128 Hz, then crop to the analysis
window — because C8b compares an EXG-only decoder against an EEG decoder, and
any preprocessing difference would confound that comparison.

One thing is deliberately NOT copied: common-average referencing. The EEG
cache's manifest records `reref: CAR`, but `build_inner_speech` never passes it
to the loader, so no EEG cache was actually re-referenced (the manifest field
is vestigial). Averaging across 8 periocular/chin electrodes would in any case
subtract the very artifact the control is trying to detect.

Alignment is asserted, not assumed
----------------------------------
The whole point of an EXG-only cell is that its rows correspond to the same
trials as the EEG cell. This script reproduces the EEG cache's selection order
(subjects sorted, sessions sorted, condition/class mask in epoch order) and
then asserts that the resulting label sequence is IDENTICAL to the EEG cache's
`y`, per subject and overall. If it is not, it raises rather than writing a
cache that would silently pair the wrong trials.

Usage
-----
    python scripts/build_exg_cache.py --source inner_speech_c0_action_128.0hz_1.0-45.0
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CACHE = Path.home() / "eeg_cache"


def build(source_key: str, cache_dir: Path, deriv: Path, force: bool = False) -> Path:
    import mne
    from src.dataio.inner_speech_derivatives_loader import (
        WINDOWS, normalize_class_codes)

    mne.set_log_level("ERROR")

    src_dir = cache_dir / source_key
    manifest = json.loads((src_dir / "manifest.json").read_text())
    cfg = manifest["config"]
    conditions = [int(c) for c in str(cfg["conditions"]).split(",")]
    classes = (1, 2, 3, 4)
    sfreq_target = float(cfg["sfreq"])
    l_freq, h_freq = float(cfg["l_freq"]), float(cfg["h_freq"])
    tmin, tmax = WINDOWS[cfg["window"]]

    out_key = source_key.replace("_128.0hz", "_EXG_128.0hz")
    out_dir = cache_dir / out_key
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"source : {source_key}")
    print(f"target : {out_key}")
    print(f"config : conditions={conditions} window={cfg['window']} "
          f"({tmin}-{tmax}s) {l_freq}-{h_freq}Hz @ {sfreq_target}Hz\n")

    subjects = sorted(p.stem for p in src_dir.glob("sub*.npz"))
    stats = {"subjects": {}, "n_trials": 0}

    for sub in subjects:
        out_f = out_dir / f"{sub}.npz"
        src = np.load(src_dir / f"{sub}.npz")
        y_src, sess_src = src["y"], src["session"]

        if out_f.exists() and not force:
            d = np.load(out_f)
            _assert_aligned(sub, d["y"], y_src, d["session"], sess_src)
            stats["subjects"][sub] = int(d["y"].shape[0])
            stats["n_trials"] += int(d["y"].shape[0])
            print(f"  {sub}: cached ({d['y'].shape[0]} trials) — verified aligned")
            continue

        Xs, ys, ss = [], [], []
        for ses_dir in sorted(p for p in (deriv / sub).glob("ses-*") if p.is_dir()):
            ses = ses_dir.name
            fif = ses_dir / f"{sub}_{ses}_exg-epo.fif"
            evp = ses_dir / f"{sub}_{ses}_events.dat"
            if not fif.exists() or not evp.exists():
                print(f"    [{sub} {ses}] missing exg-epo.fif or events.dat — skipping")
                continue

            import pickle
            with open(evp, "rb") as fh:
                ev = np.asarray(pickle.load(fh))

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ep = mne.read_epochs(fif, preload=True, verbose=False)

            if len(ep) != ev.shape[0]:
                raise RuntimeError(
                    f"{sub} {ses}: {len(ep)} EXG epochs vs {ev.shape[0]} event "
                    f"rows — refusing to guess an alignment")

            # Must read the class column exactly the way the EEG cache builder
            # did, or the two fall out of step and the epoch-order join below
            # is meaningless. See normalize_class_codes for the two encodings.
            cls, cond = normalize_class_codes(ev[:, 1]), ev[:, 2].astype(int)
            keep = np.isin(cond, conditions) & np.isin(cls, classes)
            if not keep.any():
                continue
            ep = ep[np.flatnonzero(keep)]

            # same order as the EEG loader: filter full epoch, resample, crop
            ep.filter(l_freq, h_freq, verbose=False)
            if abs(ep.info["sfreq"] - sfreq_target) > 1e-6:
                ep.resample(sfreq_target, npad="auto", verbose=False)
            ep.crop(tmin=tmin, tmax=tmax, verbose=False)

            Xs.append(ep.get_data(copy=True).astype(np.float32))
            ys.append((cond[keep] * 10 + cls[keep]).astype(np.int64))
            ss.append(np.full(int(keep.sum()),
                              int(ses.replace("ses-", "")), dtype=np.int64))

        if not Xs:
            raise RuntimeError(f"{sub}: no usable EXG sessions")

        X = np.concatenate(Xs)
        y = np.concatenate(ys)
        session = np.concatenate(ss)
        _assert_aligned(sub, y, y_src, session, sess_src)

        np.savez_compressed(out_f, X=X, y=y, session=session)
        stats["subjects"][sub] = int(len(y))
        stats["n_trials"] += int(len(y))
        print(f"  {sub}: {len(y)} trials  {X.shape[1]}ch x {X.shape[2]}t  aligned OK")

    out_manifest = dict(manifest)
    out_manifest.update({
        "key": out_key,
        "built": datetime.now().isoformat(timespec="seconds"),
        "subjects": stats["subjects"],
        "n_trials": stats["n_trials"],
        "derived_from": source_key,
        "channels": "EXG1-EXG8 (periocular / chin / mastoid), no re-reference",
        "note": ("Built by scripts/build_exg_cache.py for S2 control C8b(iii). "
                 "Trial order and labels asserted identical to the source EEG "
                 "cache, subject by subject."),
    })
    out_manifest.pop("cache_sha256", None)
    out_manifest.pop("cache_sha256_inputs", None)
    (out_dir / "manifest.json").write_text(json.dumps(out_manifest, indent=1), encoding="utf-8")

    print(f"\n{stats['n_trials']} trials written to {out_dir}")
    return out_dir


def _assert_aligned(sub, y_new, y_src, sess_new, sess_src) -> None:
    """The cache is worthless unless its rows are the source cache's rows."""
    if len(y_new) != len(y_src):
        raise RuntimeError(
            f"{sub}: EXG has {len(y_new)} trials, EEG cache has {len(y_src)}")
    if not np.array_equal(y_new, y_src):
        n_bad = int((y_new != y_src).sum())
        raise RuntimeError(
            f"{sub}: label sequence differs from the EEG cache in {n_bad} "
            f"position(s) — trial orders do not correspond")
    if not np.array_equal(sess_new, sess_src):
        raise RuntimeError(f"{sub}: session sequence differs from the EEG cache")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="inner_speech_c0_action_128.0hz_1.0-45.0")
    ap.add_argument("--cache_dir", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--deriv", type=Path,
                    default=PROJECT_ROOT / "data" / "raw" / "inner_speech" / "derivatives")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    build(a.source, a.cache_dir, a.deriv, a.force)
