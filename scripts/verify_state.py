#!/usr/bin/env python3
"""
Independently verify the current state of the project against artefacts on disk.

Every number printed here is READ FROM DISK, not asserted. Run it any time you
want to confirm what you actually have.

    python scripts/verify_state.py

Rows marked [NOW] are verifiable from current state.
Rows marked [HIST] are historical measurements from the 2026-07-20 session and
cannot be re-derived — the old broken pipeline no longer exists to re-run.
"""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE = Path.home() / "eeg_cache"
DERIV = PROJECT_ROOT / "data" / "raw" / "inner_speech" / "derivatives"


def hdr(t):
    print(f"\n{'='*70}\n  {t}\n{'='*70}")


def check(label, actual, expected, ok):
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {label:<44} {actual}   (expect {expected})")
    return ok


results = []

# ── 1. caches ────────────────────────────────────────────────────────────────
hdr("1. CACHES — trials, subjects, window (read from manifests + arrays)")

# Timepoint counts are (duration_sec * sfreq) + 1 — MNE's crop includes both
# endpoints, so a 0.5 s window at 128 Hz is 64 intervals = 65 samples.
expect = {
    "inner_speech_c0_action_128.0hz_1.0-45.0":       (10, 1128, 321),  # 2.5s
    "inner_speech_c0_cue_128.0hz_1.0-45.0":          (10, 1128,  65),  # 0.5s
    "karaone_imagined_words_t0.0-5.0_128.0hz_1.0-45.0": (14, 696, 641),  # 5.0s
}

for key, (e_sub, e_tr, e_t) in expect.items():
    d = CACHE / key
    if not d.exists():
        results.append(check(f"{key[:40]} exists", "MISSING", "present", False))
        continue
    files = sorted(d.glob("sub*.npz"))
    n_sub = len(files)
    Xs = [np.load(f) for f in files]
    n_tr = sum(int(z["y"].shape[0]) for z in Xs)
    shapes = {tuple(z["X"].shape[1:]) for z in Xs}
    n_t = list(shapes)[0][1] if len(shapes) == 1 else "MIXED"
    n_ch = list(shapes)[0][0] if len(shapes) == 1 else "MIXED"
    print(f"\n  {key}")
    results.append(check("subjects", n_sub, e_sub, n_sub == e_sub))
    results.append(check("trials",   n_tr, e_tr, n_tr == e_tr))
    results.append(check("timepoints/trial", n_t, e_t, n_t == e_t))
    print(f"         channels={n_ch}  window={n_t/128:.2f}s @128Hz")
    # class balance
    ys = np.concatenate([z["y"] for z in Xs])
    u, c = np.unique(ys, return_counts=True)
    print(f"         classes={dict(zip(u.tolist(), c.tolist()))}")

# ── 2. all 10 subjects present with full trial counts ────────────────────────
# NOTE: cache key c0 is condition code 0 = PRONOUNCED (S0-PRE-A correction).
hdr("2. PER-SUBJECT TRIAL COUNTS — pronounced speech, action window")
d = CACHE / "inner_speech_c0_action_128.0hz_1.0-45.0"
if d.exists():
    total = 0
    for f in sorted(d.glob("sub*.npz")):
        n = int(np.load(f)["y"].shape[0])
        total += n
        flag = "" if n >= 100 else "  <-- low"
        print(f"    {f.stem}: {n:4d} trials{flag}")
    print(f"    {'TOTAL':>9}: {total:4d}")
    results.append(check("total == 1128", total, 1128, total == 1128))
    results.append(check("subject count == 10", len(list(d.glob('sub*.npz'))), 10,
                         len(list(d.glob('sub*.npz'))) == 10))

# ── 3. repaired derivative files ─────────────────────────────────────────────
hdr("3. REPAIRED FILES — the two that were truncated")
for sub, ses in [("sub-09", "ses-01"), ("sub-10", "ses-03")]:
    p = DERIV / sub / ses / f"{sub}_{ses}_eeg-epo.fif"
    mb = p.stat().st_size / 1e6 if p.exists() else 0
    results.append(check(f"{sub}/{ses} size", f"{mb:.1f}MB", "~236MB", mb > 200))

# ── 4. old (superseded) config, from the historical log ──────────────────────
# Renamed to experiment_log.INVALID.csv in S0-PRE-B step 2. The pre-rename name is
# still tried so this check keeps working on an older checkout.
hdr("4. OLD EPOCH WINDOW — from results/experiment_log.INVALID.csv [HIST evidence]")
old_log = PROJECT_ROOT / "results" / "experiment_log.INVALID.csv"
if not old_log.exists():
    old_log = PROJECT_ROOT / "results" / "experiment_log.csv"
if old_log.exists():
    import csv
    with open(old_log) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        span = float(r["tmax"]) - float(r["tmin"])
        print(f"    {r['timestamp']}  {r['model']:<12} tmin={r['tmin']} tmax={r['tmax']} "
              f"(span {span}s)  acc={r['accuracy_mean']}")
    print("    ^ these runs used a 0.8s window and are ALSO leakage-affected.")
else:
    print("    (no old log found)")

# ── 5. import speed ──────────────────────────────────────────────────────────
hdr("5. IMPORT SPEED — measured now")
t = time.time(); import sklearn.metrics; t_sk = time.time() - t
t = time.time(); import torch;           t_to = time.time() - t
results.append(check("sklearn import", f"{t_sk:.2f}s", "<5s", t_sk < 5))
results.append(check("torch import",   f"{t_to:.2f}s", "<5s", t_to < 5))
print(f"         MPS available: {torch.backends.mps.is_available()}")

# ── 6. cache read speed (proves iCloud is out of the loop) ───────────────────
hdr("6. CACHE READ SPEED — full action cache into memory")
if d.exists():
    t = time.time()
    X = np.concatenate([np.load(f)["X"] for f in sorted(d.glob("sub*.npz"))])
    dt = time.time() - t
    results.append(check("load 1128 trials", f"{dt:.2f}s", "<10s", dt < 10))
    print(f"         X={X.shape}  {X.nbytes/1e6:.0f}MB in RAM  dtype={X.dtype}")
    print(f"         finite={np.isfinite(X).all()}  std={X.std():.2e}")

# ── 7. disk ──────────────────────────────────────────────────────────────────
hdr("7. DISK")
du = shutil.disk_usage("/")
print(f"    free: {du.free/2**30:.0f} GiB")
cache_mb = sum(f.stat().st_size for f in CACHE.rglob("*.npz")) / 1e6
print(f"    cache size: {cache_mb:.0f} MB at {CACHE}")
print(f"    cache is OUTSIDE iCloud: {'yes' if 'Documents' not in str(CACHE) else 'NO'}")
results.append(check("cache outside iCloud", "yes" if "Documents" not in str(CACHE)
                     else "NO", "yes", "Documents" not in str(CACHE)))

# ── 8. the known-bad trainer — quarantined in S0-PRE-B step 1 ────────────────
hdr("8. KNOWN-BAD — train_model.py leakage, now quarantined")
archived = PROJECT_ROOT / "scripts" / "_archive" / "train_model.py"
live = PROJECT_ROOT / "scripts" / "train_model.py"
results.append(check("train_model.py is quarantined",
                     "in _archive" if archived.exists() else "MISSING",
                     "in _archive", archived.exists()))
results.append(check("train_model.py not in live scripts/",
                     "absent" if not live.exists() else "STILL PRESENT",
                     "absent", not live.exists()))
if archived.exists():
    tm = archived.read_text()
    leaky = "evaluate(model, te_loader" in tm and "if val_f1 > best_f1" in tm
    # The leak must still be READABLE in the archived copy: it is the evidence for
    # why every number in experiment_log.INVALID.csv is void. Losing it would make
    # that claim unverifiable.
    results.append(check("leak still evident in archived copy",
                         str(leaky), "True", leaky))
    print("    ^ EXPECTED True. Not a bug to fix — it is the preserved evidence.")
    print("      Superseded by scripts/train.py. See scripts/_archive/README.md.")

# ── summary ──────────────────────────────────────────────────────────────────
hdr("SUMMARY")
n_pass = sum(results); n_tot = len(results)
print(f"  {n_pass}/{n_tot} checks passed")
print("""
  NOT verifiable from current state (historical, from the 2026-07-20 session):
    - "360 trials / 7 subjects"  : the old BDF pipeline that produced this is
                                   gone; recorded in MEMORY.md
    - "17min58s import"          : measured before the venv moved out of iCloud
    - "19 GB free"               : measured before brctl evict
  Take those three as session records, not as things this script proves.
""")
sys.exit(0 if n_pass == n_tot else 1)
