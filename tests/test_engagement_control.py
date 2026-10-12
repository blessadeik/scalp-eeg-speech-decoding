"""
The KaraOne engagement control must say what it claims to say.

The control trains rest-versus-imagery on training participants and asks how
the held-out participant's PROMPT windows (post-stimulus, no imagery) are
labelled. Two properties are asserted on synthetic data with a known answer:

  * prompt windows drawn from the imagery distribution are labelled imagery,
    and prompt windows drawn from the rest distribution are labelled rest -- so
    the rate measures resemblance, in both directions;
  * no participant's windows ever appear on both sides of a fold, and every
    LOSO fold holds out exactly one participant.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scripts.karaone_engagement_control as ec  # noqa: E402


def _synthetic(prompt_like: str, n_sub=6, n=40, d=12, shift=2.0, seed=0):
    rng = np.random.default_rng(seed)
    out = {"rest": [], "imagery": [], "prompt": []}
    subs = {"rest": [], "imagery": [], "prompt": []}
    for s in range(n_sub):
        for key, mu in (("rest", 0.0), ("imagery", shift),
                        ("prompt", shift if prompt_like == "imagery" else 0.0)):
            out[key].append(rng.normal(mu, 1.0, size=(n, d)))
            subs[key] += [f"s{s}"] * n
    return ({k: np.concatenate(v) for k, v in out.items()},
            {k: np.asarray(v) for k, v in subs.items()})


def test_prompt_like_imagery_is_labelled_imagery():
    F, S = _synthetic("imagery")
    r = ec.transfer_rates(F, S, seed=0)
    assert np.mean(r["prompt"]) > 0.9
    assert np.mean(r["rest"]) < 0.1


def test_prompt_like_rest_is_labelled_rest():
    F, S = _synthetic("rest")
    r = ec.transfer_rates(F, S, seed=0)
    assert np.mean(r["prompt"]) < 0.1
    assert np.mean(r["imagery"]) > 0.9


def test_loso_folds_hold_out_one_participant_and_never_straddle():
    F, S = _synthetic("rest")
    sub = np.concatenate([S["rest"], S["imagery"]])
    for held, tr, te in ec.loso_folds(sub):
        assert set(sub[te]) == {held}
        assert held not in set(sub[tr])
        assert not (set(tr) & set(te))
