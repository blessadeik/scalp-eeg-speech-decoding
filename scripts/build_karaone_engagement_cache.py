#!/usr/bin/env python3
"""
KaraOne rest / prompt / imagery windows, for the engagement control.

WHY THIS EXISTS
---------------
Paper A2 reports that KaraOne imagery-versus-rest generalizes across
participants (about 0.61 after elapsed-time controls) and states, as a
limitation, that the contrast cannot separate imagery from post-stimulus task
engagement: every rest window precedes the stimulus and every imagery window
follows it.

The recording does contain a post-stimulus window WITHOUT imagery: the ~2 s
prompt interval between clearing[k] and thinking[k], when the prompt is shown
and heard (see build_route_b_timeshift_cache.stimulus_intervals). Taking all
three windows from the same continuous recording, with identical
preprocessing, makes three contrasts possible:

    rest   = clearing offset, -2.0 to 0.0 s re stimulus onset
    prompt = stimulus onset,   0.0 to +2.0 s
    imagery= thinking onset,  ~+2 to +4 s

The rest and imagery windows are exactly the `clearing_offset_2` and
`thinking_onset_2` variants of karaone_route_b_timeshift, so the existing
'adjacent' arm (0.6099) must reproduce on this cache; that check is in
scripts/karaone_engagement_control.py.

Preprocessing is the time-shift builder's, verbatim (notch 60 Hz, band-pass
1-45 Hz, pick_types(eeg=True), common average over all 68 picked channels,
resample to 128 Hz). Writes a NEW cache directory; touches nothing existing.

    .venv_eeg/Scripts/python.exe scripts/build_karaone_engagement_cache.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict

import numpy as np
from scipy.io import loadmat

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import scripts.build_route_b_timeshift_cache as rb  # noqa: E402
from src.preprocessing.windows import (  # noqa: E402
    WindowSpec, WindowTooShort, window_bounds,
)

KEY = "karaone_engagement_128.0hz_1.0-45.0"
# (segment, anchor, win_s). No variant may overrun its segment: a window that
# left the prompt interval would contain rest or imagery.
VARIANTS = (("clearing", "offset", 2.0),
            ("stimulus", "onset", 2.0),
            ("thinking", "onset", 2.0))


def build_subject(subject: str, a) -> Dict:
    import mne
    mne.set_log_level("ERROR")
    dd = rb._data_dir(rb.KARAONE_RAW / subject)
    cnts = sorted(dd.glob("*.cnt"), key=lambda p: p.stat().st_size, reverse=True)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = mne.io.read_raw_cnt(str(cnts[0]), preload=True, verbose=False)
    orig_sf = raw.info["sfreq"]
    # ── identical to build_route_b_timeshift_cache.build_subject ───────────
    raw.notch_filter(a.notch, verbose=False)
    raw.filter(a.l_freq, a.h_freq, verbose=False)
    picks = mne.pick_types(raw.info, eeg=True, stim=False, misc=False, eog=False)
    raw.pick(picks)
    raw.set_eeg_reference("average", projection=False, verbose=False)
    if a.sfreq and abs(orig_sf - a.sfreq) > 1e-6:
        raw.resample(a.sfreq, npad="auto", verbose=False)
    data = raw.get_data().astype(np.float32)
    del raw
    C, T = data.shape
    scale = a.sfreq / orig_sf

    mat = loadmat(str(dd / "epoch_inds.mat"))
    clearing = rb._seg_list(mat, "clearing_inds")
    thinking = rb._seg_list(mat, "thinking_inds")
    speaking = rb._seg_list(mat, "speaking_inds")
    stim, n_agree, n_checked = rb.stimulus_intervals(clearing, thinking, speaking)
    segs = {"clearing": clearing, "thinking": thinking, "stimulus": stim}

    arrays, kept, latency = {}, {}, {}
    for segment, anchor, win_s in VARIANTS:
        win = int(round(win_s * a.sfreq))
        spec = WindowSpec(anchor, 0)
        rows, ids, lat_on, lat_off = [], [], [], []
        for k, seg in enumerate(segs[segment]):
            s = (int(round(seg[0] * scale)), int(round(seg[1] * scale)))
            try:
                lo, hi = window_bounds(spec, s, win, allow_overrun=False)
            except WindowTooShort:
                continue
            if lo < 0 or hi > T:
                continue
            assert s[0] <= lo and hi <= s[1], (subject, segment, k)
            rows.append(data[:, lo:hi])
            ids.append(k)
            s_on = stim[k][0] * scale
            lat_on.append((lo - s_on) / a.sfreq)
            lat_off.append((hi - s_on) / a.sfreq)
        key = rb.variant_key(segment, anchor, win_s)
        arrays[key] = np.stack(rows).astype(np.float32)
        kept[key] = np.asarray(ids, dtype=np.int64)
        latency[key] = {"window_start_re_stimulus_onset_s": float(np.median(lat_on)),
                        "window_end_re_stimulus_onset_s": float(np.median(lat_off)),
                        "n_trials_kept": int(len(ids)),
                        "n_trials_total": int(len(segs[segment]))}
        print(f"    {key:<20s} {arrays[key].shape}  "
              f"[{latency[key]['window_start_re_stimulus_onset_s']:+.3f}, "
              f"{latency[key]['window_end_re_stimulus_onset_s']:+.3f}] s", flush=True)

    out_dir = Path(a.cache_dir).expanduser() / KEY
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"sub-{subject}.npz",
                        **{f"X_{k}": v for k, v in arrays.items()},
                        **{f"ids_{k}": v for k, v in kept.items()})
    meta = {"subject": subject, "n_trials": len(thinking), "n_channels": int(C),
            "orig_sfreq": float(orig_sf), "sfreq": float(a.sfreq),
            "stimulus_crosscheck": {"checked": int(n_checked), "agree": int(n_agree)},
            "latency": latency}
    (out_dir / f"meta-{subject}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  {subject}: {C} ch, written ({time.time() - t0:.0f}s)", flush=True)
    return meta


def main(a) -> int:
    subs = rb.available_subjects()
    out_dir = Path(a.cache_dir).expanduser() / KEY
    for s in subs:
        if (out_dir / f"sub-{s}.npz").exists() and not a.force:
            print(f"  {s}: cached - skip", flush=True)
            continue
        build_subject(s, a)
    metas = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out_dir.glob("meta-*.json"))]
    manifest = {"key": KEY, "dataset": "karaone_engagement",
                "purpose": "rest / prompt / imagery windows for the engagement control",
                "variants": [rb.variant_key(*v) for v in VARIANTS],
                "config": {k: v for k, v in vars(a).items() if k != "force"},
                "subjects": {m["subject"]: m for m in metas}}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"manifest -> {out_dir / 'manifest.json'}  ({len(metas)} subjects)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", default=str(rb.DEFAULT_CACHE))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--sfreq", type=float, default=128.0)
    ap.add_argument("--l_freq", type=float, default=1.0)
    ap.add_argument("--h_freq", type=float, default=45.0)
    ap.add_argument("--notch", type=float, default=60.0)
    raise SystemExit(main(ap.parse_args()))
