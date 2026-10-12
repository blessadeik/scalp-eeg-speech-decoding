"""
train_cross_paradigm.py's splits were not in the frozen legacy capture — only
scripts/train.py's protocols were — so they are checked a second way here.

The legacy construction is transcribed verbatim below from the pre-S0
train_cross_paradigm.py (lines 51-57 and 96-107, quoted in docs/RECON_v2.md 4)
and compared against protocols.loso / protocols.loso_x_condition. Transcription
is weaker evidence than the frozen capture, and is labelled as such: it proves
the two constructions agree, not that the transcription is faithful. Read it
against docs/RECON_v2.md 4, which quotes the original.

What this rules out is the specific risk the refactor introduced: the legacy
code built a SECOND, independent group vector by remapping the overt cache's
subject order onto the imagined cache's names, and applied a paradigm mask to
train and test separately. Both are gone. If the replacement had inverted the
transfer direction — which is exactly the class of bug S0-PRE-A found — these
tests would fail.
"""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.model_selection import GroupShuffleSplit

from scripts.build_cache import DEFAULT_CACHE, load_cache
from scripts.train_cross_paradigm import CONDITION_OF, IMAGINED, OVERT
from src.eval import protocols as P

SEED = 42


def _have_both():
    return all((DEFAULT_CACHE / k / "manifest.json").exists()
               for k in (IMAGINED, OVERT))


@pytest.fixture(scope="module")
def combined():
    if not _have_both():
        pytest.skip("cross-paradigm caches not built on this machine")
    bi = load_cache(IMAGINED, load_X=False, drop_emg_flagged=False)
    bo = load_cache(OVERT, load_X=False, drop_emg_flagged=False)
    trials = tuple(bi.trials) + tuple(bo.trials)
    # para: 0 = imagined (first cache), 1 = overt — the legacy vector
    para = np.concatenate([np.zeros(len(bi.y), int), np.ones(len(bo.y), int)])
    # groups: the legacy subject index, taken from the imagined cache's order
    name_to_idx = {s: i for i, s in enumerate(bi.subject_order)}
    groups = np.array([name_to_idx[t.subject] for t in trials])
    return trials, para, groups


def _legacy_folds(para, groups, transfer_train=None, transfer_test=None):
    """Verbatim transcription of the pre-S0 split construction."""
    pmap = {"imagined": 0, "overt": 1}
    out = {}
    for s in sorted(np.unique(groups)):
        te_mask = groups == s
        tr_mask = ~te_mask
        if transfer_train is not None:
            tr_mask = tr_mask & (para == pmap[transfer_train])
            te_mask = te_mask & (para == pmap[transfer_test])
        tr_rows = np.flatnonzero(tr_mask)
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
        tri, vai = next(gss.split(np.zeros(len(tr_rows)), None, groups[tr_rows]))
        out[int(s)] = (sorted(tr_rows[tri].tolist()),
                       sorted(tr_rows[vai].tolist()),
                       sorted(np.flatnonzero(te_mask).tolist()))
    return out


def _new_folds(gen, trials):
    subjects = sorted({t.subject for t in trials})
    rank = {s: i for i, s in enumerate(subjects)}
    return {rank[meta["test_subject"]]: (sorted(int(i) for i in tr),
                                         sorted(int(i) for i in va),
                                         sorted(int(i) for i in te))
            for tr, va, te, meta in gen}


def test_mixed_loso_matches_the_legacy_construction(combined):
    trials, para, groups = combined
    assert _new_folds(P.loso(trials, seed=SEED, val_frac=0.2), trials) == \
        _legacy_folds(para, groups)


@pytest.mark.parametrize("train,test", [("imagined", "overt"),
                                        ("overt", "imagined")])
def test_transfer_matches_the_legacy_construction(combined, train, test):
    trials, para, groups = combined
    gen = P.loso_x_condition(trials, CONDITION_OF[test], seed=SEED, val_frac=0.2)
    assert _new_folds(gen, trials) == _legacy_folds(para, groups, train, test)


def test_transfer_direction_is_read_from_the_data_not_asserted(combined):
    # The S0-PRE-A bug was a constant claiming which cache held which
    # condition. Here the condition comes off the trial, so a mislabelled cache
    # constant cannot silently reverse the direction.
    trials, _, _ = combined
    assert CONDITION_OF == {"imagined": "inner", "overt": "pronounced"}
    for tr, va, te, meta in P.loso_x_condition(trials, "pronounced", seed=SEED):
        assert {trials[i].condition for i in te} == {"pronounced"}
        assert {trials[i].condition for i in tr} == {"inner"}
        break
