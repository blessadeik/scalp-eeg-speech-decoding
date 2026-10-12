#!/usr/bin/env python3
"""
Can KaraOne imagery-versus-rest be told apart from post-stimulus engagement?

WHY THIS EXISTS
---------------
Paper A2 reports that imagery versus rest generalizes across participants at
about 0.61 after elapsed-time controls, and lists as a limitation that the
contrast cannot separate imagery from the engagement that follows the
stimulus: every rest window precedes the stimulus and every imagery window
follows it. The recording contains a post-stimulus window without imagery, the
~2 s prompt interval. Using it, four analyses, all LOSO, all on the same
decoder, channels and preprocessing as scripts/route_b_time_controls.py:

  A  rest vs imagery   reproduces the published 'adjacent' arm (0.6099); a
                        mismatch aborts the run, because the new cache would
                        then not be the old one.
  B  rest vs prompt     how much of A a stimulus alone produces.
  C  prompt vs imagery  both post-stimulus; what imagery adds beyond the
                        stimulus. Still confounded with perceiving versus
                        imagining, which is stated, not hidden.
  D  transfer           train A on training participants, label the held-out
                        participant's prompt windows. If prompt is labelled
                        imagery about as often as imagery is, A reads
                        post-stimulus engagement; if about as often as rest,
                        A reads something specific to the imagery interval.

Positive contrasts get a 200-draw within-participant shuffle control. Every
contrast is logged through ResultLogger with its real per-fold predictions.

    .venv_eeg/Scripts/python.exe scripts/karaone_engagement_control.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval.shuffle_control import run_shuffle_control  # noqa: E402
from src.eval.stats import binom_sig_threshold, group_test  # noqa: E402
from src.models.bandpower import FILTER_BANK, bandpower_features, make_classifier  # noqa: E402

KEY = "karaone_engagement_128.0hz_1.0-45.0"
SFREQ, WIN = 128.0, 2.0
WINDOWS = {"rest": "clearing_offset_2", "prompt": "stimulus_onset_2",
           "imagery": "thinking_onset_2"}
ADJACENT_PUBLISHED = 0.6099      # route_b 'adjacent' arm, the reproduction target
OUT_JSON = ROOT / "result_logs" / "karaone_engagement_control.json"
OUT_MD = ROOT / "result_logs" / "karaone_engagement_control.md"


def loso_folds(sub: np.ndarray) -> Iterator[Tuple[str, np.ndarray, np.ndarray]]:
    for s in sorted(set(sub.tolist())):
        te = np.flatnonzero(sub == s)
        tr = np.flatnonzero(sub != s)
        yield s, tr, te


def transfer_rates(F: Dict[str, np.ndarray], S: Dict[str, np.ndarray],
                   seed: int = 42) -> Dict[str, list]:
    """Per held-out participant, the fraction of rest, prompt and imagery
    windows labelled 'imagery' by a rest-vs-imagery model trained on the others."""
    X = np.concatenate([F["rest"], F["imagery"]])
    y = np.concatenate([np.zeros(len(F["rest"]), int), np.ones(len(F["imagery"]), int)])
    sub = np.concatenate([S["rest"], S["imagery"]])
    out = {"subject": [], "rest": [], "prompt": [], "imagery": []}
    for s, tr, _ in loso_folds(sub):
        clf = make_classifier(seed).fit(X[tr], y[tr])
        out["subject"].append(s)
        for key in ("rest", "prompt", "imagery"):
            rows = S[key] == s
            out[key].append(float(clf.predict(F[key][rows]).mean()))
    return out


def load() -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], dict]:
    from src.preprocessing.channels import select_channels
    d = Path.home() / "eeg_cache" / KEY
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    F, S, T = {k: [] for k in WINDOWS}, {k: [] for k in WINDOWS}, {k: [] for k in WINDOWS}
    for npz in sorted(d.glob("sub-*.npz")):
        s = npz.stem.replace("sub-", "")
        with np.load(npz) as z:
            for name, var in WINDOWS.items():
                X, _ = select_channels(z[f"X_{var}"], "scalp", rereference=True)
                F[name].append(bandpower_features(X, SFREQ, 0.0, (0.0, WIN), list(FILTER_BANK)))
                S[name].append(np.array([s] * len(X)))
                T[name].append(z[f"ids_{var}"])
    cat = lambda D: {k: np.concatenate(v) for k, v in D.items()}  # noqa: E731
    return cat(F), cat(S), cat(T), man


def contrast(F, S, T, a: str, b: str, seed: int):
    X = np.concatenate([F[a], F[b]])
    y = np.concatenate([np.zeros(len(F[a]), int), np.ones(len(F[b]), int)])
    sub = np.concatenate([S[a], S[b]])
    tid = np.concatenate([T[a], T[b]])
    return X, y, sub, tid


def score(X, y, sub, tid, seed, keep=False):
    per, thr, folds = [], [], []
    for s, tr, te in loso_folds(sub):
        shared = set(zip(sub[tr].tolist(), tid[tr].tolist())) & set(zip(sub[te].tolist(), tid[te].tolist()))
        assert not shared, f"{len(shared)} trials straddle the split"
        pred = make_classifier(seed).fit(X[tr], y[tr]).predict(X[te])
        per.append(float((pred == y[te]).mean()))
        thr.append(binom_sig_threshold(len(te), 2))
        if keep:
            h = hashlib.sha256(",".join(f"{a}:{b}" for a, b in sorted(zip(sub[te].tolist(), tid[te].tolist()))).encode()).hexdigest()
            folds.append((s, y[te], pred, h, len(tr)))
    return per, thr, folds


def log_contrast(name, a, b, per, thr, folds, shuffle, n_features, man, seed):
    from src.utils.result_logger import ResultLogger
    logger = ResultLogger(
        model="bandpower_lr", dataset="karaone", protocol="LOSO",
        task=f"ENGAGEMENT_{name}", task_name=f"karaone_engagement_{name}",
        class_names=[a, b],
        config={"contrast": name, "windows": {a: WINDOWS[a], b: WINDOWS[b]},
                "window_s": WIN, "channels": "scalp_62_rereferenced",
                "features": "log band power, 6-band bank 1-45 Hz",
                "n_features": int(n_features), "C": 0.1, "seed": seed, "cache": KEY,
                "omp_num_threads": os.environ.get("OMP_NUM_THREADS")},
        seed=seed, device="cpu",
        val_source="none - this model performs no model selection",
        cache=KEY, cache_sha256=man.get("cache_sha256", ""),
        alignment_mode="none", normalization_mode="log_bandpower_train_scaler",
        uses_target_unlabelled=False,
        notes=("KaraOne engagement control (Paper A2 limitation). All three windows "
               "come from the same continuous recording with identical preprocessing; "
               "62 scalp channels re-referenced to their own mean; LOSO; trials never "
               "straddle a fold (asserted)."))
    for s, yt, yp, h, ntr in folds:
        logger.add_fold(f"heldout-{s}", yt, yp, split_hash=h, n_train=ntr, n_val=0)
    if shuffle is not None:
        logger.set_shuffle_control(shuffle)
    logger.write(verbose=False)
    return logger.run_id


def main(a) -> int:
    t0 = time.time()
    F, S, T, man = load()
    n_feat = F["rest"].shape[1]
    print(f"loaded {len(set(S['rest']))} participants; windows: "
          + ", ".join(f"{k}={len(v)}" for k, v in F.items()), flush=True)
    results = {}
    for name, (x, y_) in {"rest_vs_imagery": ("rest", "imagery"),
                          "rest_vs_prompt": ("rest", "prompt"),
                          "prompt_vs_imagery": ("prompt", "imagery")}.items():
        X, y, sub, tid = contrast(F, S, T, x, y_, a.seed)
        per, thr, folds = score(X, y, sub, tid, a.seed, keep=True)
        g = group_test(per, 0.5)
        acc = float(np.mean(per))
        if name == "rest_vs_imagery" and abs(acc - ADJACENT_PUBLISHED) > 5e-4:
            raise SystemExit(f"rest_vs_imagery = {acc:.4f} does not reproduce the "
                             f"published adjacent arm {ADJACENT_PUBLISHED}; the new "
                             f"cache is not the old one, so nothing here is comparable")
        shuffle = None
        if g["wilcoxon_p"] < 0.05:
            def run_once(perm, draw):
                return float(np.mean(score(X, perm, sub, tid, a.seed)[0]))
            shuffle = run_shuffle_control(run_once, y, list(sub), n_shuffle=a.n_shuffle,
                                          seed=a.seed, observed=acc, chance=0.5,
                                          progress_every=max(1, a.n_shuffle // 4))
        rid = log_contrast(name, x, y_, per, thr, folds, shuffle, n_feat, man, a.seed)
        results[name] = {"accuracy": acc, "per_subject": per,
                         "threshold": float(np.mean(thr)),
                         "n_above": int(sum(p >= t for p, t in zip(per, thr))),
                         "n_subjects": len(per), "wilcoxon_p": float(g["wilcoxon_p"]),
                         "ci95": [float(g["ci95_lo"]), float(g["ci95_hi"])],
                         "shuffle": (None if shuffle is None else
                                     {k: shuffle[k] for k in ("null_mean", "null_p95", "p_empirical", "verdict") if k in shuffle}),
                         "run_id": rid}
        print(f"  {name:18s} acc {acc:.4f}  {results[name]['n_above']}/{len(per)}  "
              f"p {g['wilcoxon_p']:.4g}  run {rid}", flush=True)

    tr = transfer_rates(F, S, a.seed)
    from scipy.stats import wilcoxon
    p_vs_rest = float(wilcoxon(tr["prompt"], tr["rest"], alternative="greater").pvalue)
    p_vs_img = float(wilcoxon(tr["imagery"], tr["prompt"], alternative="greater").pvalue)
    results["transfer"] = {
        "rate_imagery_label": {k: float(np.mean(tr[k])) for k in ("rest", "prompt", "imagery")},
        "per_subject": tr,
        "p_prompt_gt_rest": p_vs_rest, "p_imagery_gt_prompt": p_vs_img,
        "note": "fraction of each window type labelled 'imagery' by a rest-vs-imagery "
                "model trained on the other participants (LOSO)"}
    r = results["transfer"]["rate_imagery_label"]
    print(f"  transfer: labelled imagery -> rest {r['rest']:.3f}, prompt {r['prompt']:.3f}, "
          f"imagery {r['imagery']:.3f}; p(prompt>rest) {p_vs_rest:.4g}, "
          f"p(imagery>prompt) {p_vs_img:.4g}", flush=True)

    OUT_JSON.write_text(json.dumps({"cache": KEY, "seed": a.seed, "n_shuffle": a.n_shuffle,
                                    "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                                    "wall_clock_s": round(time.time() - t0, 1),
                                    "results": results}, indent=1), encoding="utf-8")
    md = ["# KaraOne engagement control", "",
          "Generated by `scripts/karaone_engagement_control.py`. Do not edit by hand.", "",
          "| contrast | accuracy | n >= thr | Wilcoxon p | 95% CI | null mean | null 95th | run |",
          "|---|---|---|---|---|---|---|---|"]
    for k in ("rest_vs_imagery", "rest_vs_prompt", "prompt_vs_imagery"):
        v = results[k]
        sh = v["shuffle"] or {}
        md.append(f"| {k} | {v['accuracy']:.4f} | {v['n_above']}/{v['n_subjects']} | "
                  f"{v['wilcoxon_p']:.4g} | [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] | "
                  f"{sh.get('null_mean', float('nan')):.4f} | {sh.get('null_p95', float('nan')):.4f} | {v['run_id']} |")
    md += ["", "Transfer (rest-vs-imagery model, LOSO): fraction labelled imagery -- "
           f"rest {r['rest']:.3f}, prompt {r['prompt']:.3f}, imagery {r['imagery']:.3f}; "
           f"one-sided Wilcoxon prompt > rest p = {p_vs_rest:.4g}, imagery > prompt p = {p_vs_img:.4g}."]
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON.name}, {OUT_MD.name}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_shuffle", type=int, default=200)
    raise SystemExit(main(ap.parse_args()))
