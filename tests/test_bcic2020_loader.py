"""
BCIC2020-3 loader guards.

The load-bearing one is `test_per_trial_filtering_does_not_leak_between_trials`.
This dataset's "continuous" recording is concatenated epochs with zero
inter-trial signal, so the project's usual filter-then-epoch order would mix
each trial with its neighbour — and under within_subject k-fold neighbours land
in different folds. That is PROTOCOL.md invariant 4 breached in preprocessing,
where no split assertion can see it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.dataio.bcic2020_loader import (
    CLASS_CODES, CLASSES, N_SAMPLES_PER_TRIAL, SFREQ_NATIVE, list_runs,
    load_bcic_run,
)

ROOT = Path("data/raw/bcic2020_3")
pytestmark = pytest.mark.skipif(not (ROOT / "participants.tsv").exists(),
                                reason="BCIC2020-3 not downloaded")


def test_class_codes_are_frozen_in_competition_order():
    """Alphabetising would renumber the classes and leave accuracy unchanged."""
    assert CLASSES == ("Hello", "Help me", "Stop", "Thank you", "Yes")
    assert CLASS_CODES == {"Hello": 1, "Help me": 2, "Stop": 3,
                           "Thank you": 4, "Yes": 5}


def test_all_fifteen_subjects_and_three_runs_are_present():
    runs = list_runs(ROOT)
    assert len({s for s, _ in runs}) == 15
    assert {r for _, r in runs} == {"00", "01", "02"}
    assert len(runs) == 45


def test_a_run_loads_with_the_expected_shape():
    r = load_bcic_run(ROOT, "01", "00", sfreq_target=None)
    assert r.X.shape == (300, 64, N_SAMPLES_PER_TRIAL)
    assert r.y.shape == (300,)
    assert set(np.unique(r.y)) <= set(CLASS_CODES.values())
    assert r.sfreq == SFREQ_NATIVE
    assert np.isfinite(r.X).all()


def test_resampling_changes_only_the_time_axis():
    r = load_bcic_run(ROOT, "01", "01", sfreq_target=128.0)
    assert r.X.shape[0] == 50 and r.X.shape[1] == 64
    assert r.X.shape[2] == round(N_SAMPLES_PER_TRIAL * 128.0 / SFREQ_NATIVE)
    assert r.sfreq == 128.0


def test_validation_and_test_runs_are_fifty_trials():
    for run in ("01", "02"):
        r = load_bcic_run(ROOT, "03", run, sfreq_target=None)
        assert len(r.y) == 50, f"run {run} should hold 50 trials"


def test_labels_are_balanced_across_the_five_classes():
    r = load_bcic_run(ROOT, "02", "00", sfreq_target=None)
    counts = np.bincount(r.y, minlength=6)[1:]
    assert counts.min() == counts.max() == 60, "training run is 60 per class"


def test_per_trial_filtering_does_not_leak_between_trials():
    """
    The invariant this dataset threatens.

    Zero one trial in the raw signal and filter. Under per-trial filtering that
    trial stays zero -- no neighbour can bleed into it. Under the continuous
    filtering used elsewhere in this project it would not, because a 1 Hz FIR's
    impulse response is longer than one 3.105 s trial.
    """
    from src.synthetic.injection import band_component

    rng = np.random.default_rng(0)
    n_trials = 6
    X = rng.normal(size=(n_trials, 4, N_SAMPLES_PER_TRIAL)) * 1e-5
    X[2] = 0.0                                    # the silent trial

    per_trial = band_component(X, SFREQ_NATIVE, (1.0, 45.0))
    assert np.abs(per_trial[2]).max() == 0.0, "a neighbour bled into trial 2"

    # The counterfactual: the same data filtered as one concatenated run.
    import mne
    mne.set_log_level("ERROR")
    flat = X.transpose(1, 0, 2).reshape(4, -1)
    filt = mne.filter.filter_data(flat, SFREQ_NATIVE, 1.0, 45.0, verbose=False)
    back = filt.reshape(4, n_trials, N_SAMPLES_PER_TRIAL).transpose(1, 0, 2)
    assert np.abs(back[2]).max() > 0.0, (
        "continuous filtering was expected to leak into the silent trial; if it "
        "no longer does, this dataset's hazard has changed and the loader's "
        "default should be revisited")


def test_continuous_mode_is_available_but_is_not_the_default():
    """It exists to measure the leak, not to produce a reported number."""
    import inspect
    sig = inspect.signature(load_bcic_run)
    assert sig.parameters["filter_mode"].default == "per_trial"


def test_unknown_filter_mode_raises():
    with pytest.raises(ValueError, match="filter_mode"):
        load_bcic_run(ROOT, "01", "01", filter_mode="nonsense",
                      sfreq_target=None)
