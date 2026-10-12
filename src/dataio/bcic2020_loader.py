"""
BCI Competition 2020, Track 3 — imagined speech of five spoken phrases.

WHY THIS DATASET
----------------
The project's two in-house corpora both failed to validate the pipeline on
speech content: ds003626 overt was MUSCULAR (S2 C8) and KaraOne spoken was
MUSCULAR (S17). ds006104 was ingested next and turned out to contain no
imagined and no overt speech at all — it is a perception task — so it cannot
address the research question, which is decoding a word a participant is
IMAGINING or PRODUCING, and matching that signal across participants.

This dataset can. 15 subjects imagine saying one of five phrases:

    Hello · Help me · Stop · Thank you · Yes

and it has the best trial density in the project by some margin:

    KaraOne imagined words    696 trials   14 subj    ~12 per class per subject
    ds003626 inner           2236 trials   10 subj    ~56 per class per subject
    BCIC2020-3               6000 trials   15 subj     80 per class per subject

64 channels, 256 Hz, perfectly balanced (1,200 trials per class), three runs
per subject (300 train / 50 val / 50 test in the competition's split). All
three runs are LABELLED — the test labels came from the competition answer
sheet — so all 400 trials per subject are usable. Curated to BIDS by Pierre
Guetschel; SHA256 of every EDF is verified against the NEMAR manifest at
download.

THE TRAP: "CONTINUOUS" HERE MEANS CONCATENATED EPOCHS
-----------------------------------------------------
The BIDS conversion concatenated the competition's already-epoched data into
one continuous recording per run. Measured, not assumed: all 5,955 consecutive
trial pairs in the dataset are EXACTLY back-to-back (inter-trial gap 0.0 s, no
exceptions), and each run's EDF length equals n_trials x 3.10546875 s. There is
no inter-trial signal whatsoever.

That breaks this project's usual preprocessing order. Everywhere else
(ds003626, KaraOne) the band-pass is applied to the genuinely continuous
recording BEFORE epoching, because a 1 Hz high-pass is not realizable on a
short window — see the S17 wide-cache note in docs/DATASETS.md 2.3b. Doing that
here would filter each trial together with its NEIGHBOURING TRIAL: a 1 Hz FIR
has an impulse response of roughly 3.3 s, longer than one 3.105 s trial.

Under `within_subject` k-fold, adjacent trials land in different folds, so a
test trial would carry signal filtered in from a training trial. That is
PROTOCOL.md invariant 4 — content from one trial must never cross a split —
violated in preprocessing rather than in the splitter, where no assertion would
catch it.

So band-limiting here is PER TRIAL, by brick-wall rFFT masking of the 795-sample
epoch (`src.synthetic.injection.band_component`, the same operator S17 used for
its V4 band cells). It has no filter-length constraint. It does wrap
circularly, which is a real cost and is applied identically to every trial and
every band, so comparisons within this dataset are fair while comparisons of
absolute numbers against the 1-45 Hz FIR caches of the other corpora are not.
`filter_mode="continuous"` is offered only to demonstrate the leak; it is not
the default and its docstring says so.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = ["CLASSES", "CLASS_CODES", "N_SAMPLES_PER_TRIAL", "SFREQ_NATIVE",
           "BcicRun", "load_bcic_run", "list_runs"]

# The five imagined phrases, in the competition's label order (value 1..5 in
# events.tsv). Sorted alphabetically would silently renumber the classes, so the
# order is taken from the data and frozen here.
CLASSES: Tuple[str, ...] = ("Hello", "Help me", "Stop", "Thank you", "Yes")
CLASS_CODES: Dict[str, int] = {c: i + 1 for i, c in enumerate(CLASSES)}

SFREQ_NATIVE = 256.0
TRIAL_S = 3.10546875
N_SAMPLES_PER_TRIAL = 795          # 3.10546875 * 256, exact


@dataclass(frozen=True)
class BcicRun:
    """One subject-run: trials already cut, plus everything provenance needs."""
    subject: str                   # "01".."15"
    run: str                       # "00" train, "01" val, "02" test
    X: np.ndarray                  # (n_trials, n_channels, n_times), volts
    y: np.ndarray                  # (n_trials,) class codes 1..5
    ch_names: List[str]
    sfreq: float
    prompts: List[str]             # the phrase per trial, e.g. "Help me"


def list_runs(root: Union[str, Path]) -> List[Tuple[str, str]]:
    """(subject, run) pairs present under `root`, sorted."""
    root = Path(root)
    out = []
    for p in sorted(root.glob("sub-*/eeg/*_events.tsv")):
        name = p.name
        out.append((name.split("sub-")[1][:2], name.split("run-")[1][:2]))
    return sorted(set(out))


def _read_events(path: Path) -> Tuple[np.ndarray, List[str]]:
    """Class codes and prompts, in trial order. utf-8-sig: the files carry a BOM."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    prompts = [r["trial_type"].strip() for r in rows]
    unknown = sorted({p for p in prompts if p not in CLASS_CODES})
    if unknown:
        raise ValueError(f"{path.name}: unknown prompt(s) {unknown}; expected "
                         f"{list(CLASSES)}")
    # `value` is the competition's own code. Cross-check it against our frozen
    # mapping rather than trusting either alone -- a silent renumbering would
    # permute the classes and leave every accuracy metric unchanged.
    for r, p in zip(rows, prompts):
        if int(r["value"]) != CLASS_CODES[p]:
            raise ValueError(
                f"{path.name}: prompt {p!r} carries value {r['value']} but this "
                f"loader maps it to {CLASS_CODES[p]}. The class encoding has "
                f"changed; refusing to guess.")
    return np.array([CLASS_CODES[p] for p in prompts], dtype=np.int64), prompts


def _assert_contiguous(path: Path) -> None:
    """
    The epochs-concatenated layout this loader depends on.

    If a future release ever inserts real inter-trial signal, reshaping the run
    into trials would silently misalign every epoch, so it is checked rather
    than assumed.
    """
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    onsets = [float(r["onset"]) for r in rows]
    durs = [float(r["duration"]) for r in rows]
    if any(abs(d - TRIAL_S) > 1e-9 for d in durs):
        raise ValueError(f"{path.name}: trial durations are not all {TRIAL_S} s")
    for a, da, b in zip(onsets, durs, onsets[1:]):
        if abs((a + da) - b) > 1e-9:
            raise ValueError(
                f"{path.name}: trials are not back-to-back (gap at onset {a}). "
                f"This loader reshapes the run into fixed-length trials and "
                f"that is only valid for the concatenated-epoch layout.")


def load_bcic_run(root: Union[str, Path], subject: str, run: str, *,
                  l_freq: Optional[float] = 1.0,
                  h_freq: Optional[float] = 45.0,
                  sfreq_target: Optional[float] = 128.0,
                  reref: Optional[str] = "CAR",
                  filter_mode: str = "per_trial",
                  channels: Optional[Sequence[str]] = None) -> BcicRun:
    """
    Load one subject-run as trials.

    filter_mode
        "per_trial"  (default, CORRECT) brick-wall rFFT band mask applied to
            each 3.105 s trial independently. No filter-length constraint and,
            critically, no leakage between neighbouring trials.
        "continuous" applies an FIR to the concatenated run before cutting it.
            This is the project's convention everywhere else and is WRONG here:
            the "continuous" signal is concatenated epochs, so a 1 Hz FIR whose
            impulse response (~3.3 s) exceeds one trial (3.105 s) mixes each
            trial with its neighbour, and adjacent trials land in different
            folds under within_subject k-fold. Provided only so the size of that
            leak can be measured; never use it for a reported number.
    """
    import mne
    mne.set_log_level("ERROR")

    root = Path(root)
    stem = f"sub-{subject}/eeg/sub-{subject}_task-imaginedSpeech_run-{run}_eeg"
    edf = root / f"{stem}.edf"
    events_p = root / f"{stem.replace('_eeg', '_events')}.tsv"
    if not edf.exists():
        raise FileNotFoundError(edf)

    _assert_contiguous(events_p)
    y, prompts = _read_events(events_p)

    raw = mne.io.read_raw_edf(edf, preload=True, verbose=False)
    if channels is not None:
        raw.pick(list(channels))
    if reref and reref.upper() == "CAR":
        raw.set_eeg_reference("average", projection=False, verbose=False)

    if filter_mode == "continuous":
        raw.filter(l_freq, h_freq, verbose=False)

    data = raw.get_data()                       # (n_ch, n_times), volts
    n_ch, n_times = data.shape
    n_trials = len(y)
    want = n_trials * N_SAMPLES_PER_TRIAL
    if n_times < want:
        raise ValueError(
            f"{edf.name}: {n_times} samples for {n_trials} trials x "
            f"{N_SAMPLES_PER_TRIAL}; the recording is shorter than its events.")
    # EDF pads to a whole number of records, so trailing samples beyond the last
    # trial are expected and dropped.
    X = data[:, :want].reshape(n_ch, n_trials, N_SAMPLES_PER_TRIAL)
    X = np.ascontiguousarray(X.transpose(1, 0, 2))

    if filter_mode == "per_trial" and (l_freq or h_freq):
        from src.synthetic.injection import band_component
        lo = l_freq if l_freq else 0.0
        hi = h_freq if h_freq else SFREQ_NATIVE / 2
        X = band_component(X, SFREQ_NATIVE, (lo, hi))
    elif filter_mode not in ("per_trial", "continuous"):
        raise ValueError(f"unknown filter_mode {filter_mode!r}")

    if sfreq_target and sfreq_target != SFREQ_NATIVE:
        # Resample per trial. The trials are independent objects now, so this is
        # also where the concatenation stops mattering.
        n_out = int(round(N_SAMPLES_PER_TRIAL * sfreq_target / SFREQ_NATIVE))
        X = mne.filter.resample(
            X.astype(np.float64), up=n_out, down=N_SAMPLES_PER_TRIAL, axis=-1)
        sfreq = sfreq_target
    else:
        sfreq = SFREQ_NATIVE

    return BcicRun(subject=subject, run=run, X=X.astype(np.float32), y=y,
                   ch_names=list(raw.ch_names), sfreq=float(sfreq),
                   prompts=prompts)
