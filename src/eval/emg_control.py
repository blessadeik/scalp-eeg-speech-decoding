"""
The ds003626 authors' EMG rejection criterion, reimplemented so it can be
applied to the PRONOUNCED condition, which they excluded from it by name.

Why this module exists
----------------------
Nieto et al. tag EMG-contaminated trials from the two chin/neck electrodes
EXG7 and EXG8, and ship the result in each session's `report.pkl`. But their
control skips condition 0:

    # Python_Processing/lib/EMG_Control.py
    # Trials of Pronounced condition are excluded in the EMG control
    Pronunced_id = 0
    ...
        if not (Y[n_trial, 2] == Pronunced_id):
            ...
            EMG_reject[n_trial] = 1

The exclusion is physiologically necessary — overt speech *must* produce EMG,
so rejecting on an EMG criterion would discard the condition entirely — but it
means condition 0's contamination is UNMEASURED, not absent. Zero of the 115
shipped flags fall in cond0. Our whole positive control (0.3422 within-subject
4-class, the only above-threshold word result in the project) sits on those
trials, so "unmeasured" is not good enough.

What this module does
---------------------
Reimplements `EMG_control_single_th` verbatim and runs it on cond0 as well.

Two properties make the result trustworthy rather than a re-derivation we
invented:

1. The THRESHOLD is not recomputed. Each `report.pkl` already stores
   `Baseline_EXG7_mean/std` and `Baseline_EXG8_mean/std` — the authors' own
   baseline statistics from their own baseline recording. We read those and
   form `threshold = mean + 3*std` exactly as they do. No baseline block is
   re-derived, so no reimplementation error can enter through that path.

2. The trial statistic IS recomputed, and is validated against ground truth:
   on cond1 and cond2, where the authors' flags exist, our recomputation must
   reproduce their flagged trial set EXACTLY. `validate_against_report` asserts
   that. Only once it passes is the same code applied to cond0.

Parameters are the authors' own, from
`Python_Processing/InnerSpeech_preprocessing.py`:

    low_f=1, high_f=20, t_min=1, t_max=3.5,
    window_len=0.5, window_step=0.05, std_times=3,
    t_min_baseline=0, t_max_baseline=15

NOTE on `t_min`/`t_max`. `calculate_power_windowed` indexes the trial array by
`round(t_min * fc)` — a raw SAMPLE offset, not a time relative to the epoch's
`tmin`. The derivative epochs start at tmin=-0.5 s, so the authors' t_min=1.0
lands at epoch time +0.5 s and t_max=3.5 at +3.0 s. Their EMG window is
therefore 0.5-3.0 s in epoch time, offset half a second earlier than our
1.0-3.5 s analysis window. We reproduce their indexing literally rather than
"correcting" it, because the point is to apply THEIR criterion; a corrected
variant would no longer be validated by their flags.

Reference
---------
Nieto, Peterson, Rufiner, Kamienkowski & Spies (2022). Sci Data 9:52.
Source: https://github.com/N-Nieto/Inner_Speech_Dataset
"""

from __future__ import annotations

import pickle
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DERIV = PROJECT_ROOT / "data" / "raw" / "inner_speech" / "derivatives"

# The authors' parameters. Do not tune these — a tuned threshold would no
# longer be the criterion their flags validate.
LOW_F = 1.0
HIGH_F = 20.0
T_MIN = 1.0
T_MAX = 3.5
WINDOW_LEN = 0.5
WINDOW_STEP = 0.05
STD_TIMES = 3.0

PRONOUNCED_ID = 0  # the condition their control excludes


def calculate_power_windowed(
    signal_data: np.ndarray,
    fc: int,
    window_len: float = WINDOW_LEN,
    window_step: float = WINDOW_STEP,
    t_min: float = T_MIN,
    t_max: float = T_MAX,
) -> Tuple[float, float]:
    """
    Mean and SD of windowed energy — a verbatim port of the authors' helper.

    Kept structurally identical to `lib/data_processing.calculate_power_windowed`
    including the loop's termination condition, which evaluates
    `final_sample <= last_sample` BEFORE recomputing `final_sample`, so the
    final window overhangs `t_max` by up to one window length. That is their
    behaviour and reproducing it is the point.
    """
    initial_sample = round(t_min * fc)
    last_sample = round(t_max * fc)

    fc_window_len = round(fc * window_len)
    fc_window_step = round(fc * window_step)

    power: List[float] = []
    final_sample = 0

    while final_sample <= last_sample:
        final_sample = initial_sample + fc_window_len
        signal_cut = signal_data[initial_sample:final_sample]
        pwr = np.sum(signal_cut ** 2, axis=0) / signal_cut.size
        initial_sample = initial_sample + fc_window_step
        power.append(float(pwr))

    return float(np.mean(power)), float(np.std(power))


# ── per-session computation ─────────────────────────────────────────────────

@dataclass
class SessionEMG:
    """One session's recomputed EMG statistics, keyed by epoch index."""
    subject: str
    session: str
    n_epochs: int
    condition: np.ndarray          # (n_epochs,) condition code per epoch
    power_exg7: np.ndarray         # (n_epochs,) mean windowed energy
    power_exg8: np.ndarray
    threshold_7: float
    threshold_8: float
    exceeds: np.ndarray            # (n_epochs,) bool, criterion met (any condition)
    author_flags: np.ndarray       # (n_epochs,) bool, as shipped in report.pkl

    @property
    def our_flags_non_pronounced(self) -> np.ndarray:
        """Our criterion with the authors' cond0 exclusion applied — this is
        what must equal `author_flags`."""
        return self.exceeds & (self.condition != PRONOUNCED_ID)


def _read_report(deriv: Path, sub: str, ses: str) -> Dict:
    p = deriv / sub / ses / f"{sub}_{ses}_report.pkl"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(p, "rb") as fh:
            return pickle.load(fh)


def _read_events(deriv: Path, sub: str, ses: str) -> np.ndarray:
    p = deriv / sub / ses / f"{sub}_{ses}_events.dat"
    with open(p, "rb") as fh:
        return np.asarray(pickle.load(fh))


def compute_session_emg(deriv: Path, sub: str, ses: str) -> SessionEMG:
    """Recompute the authors' EMG statistic for every epoch of one session."""
    import mne
    mne.set_log_level("ERROR")

    fif = deriv / sub / ses / f"{sub}_{ses}_exg-epo.fif"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ep = mne.read_epochs(fif, preload=True, verbose=False)
        ep.filter(LOW_F, HIGH_F, verbose=False)

    fc = int(round(ep.info["sfreq"]))
    i7 = ep.ch_names.index("EXG7")
    i8 = ep.ch_names.index("EXG8")
    data = np.abs(ep.get_data(copy=True))      # rectified, as the authors do

    n = data.shape[0]
    p7 = np.empty(n)
    p8 = np.empty(n)
    for t in range(n):
        p7[t], _ = calculate_power_windowed(data[t, i7], fc)
        p8[t], _ = calculate_power_windowed(data[t, i8], fc)

    report = _read_report(deriv, sub, ses)
    thr7 = report["Baseline_EXG7_mean"] + STD_TIMES * report["Baseline_EXG7_std"]
    thr8 = report["Baseline_EXG8_mean"] + STD_TIMES * report["Baseline_EXG8_std"]

    events = _read_events(deriv, sub, ses)
    if events.shape[0] != n:
        raise RuntimeError(
            f"{sub} {ses}: {n} EXG epochs vs {events.shape[0]} event rows — "
            f"cannot align, refusing to guess")
    condition = events[:, 2].astype(int)

    author_flags = np.zeros(n, dtype=bool)
    idx = np.asarray(report.get("EMG_trials", []), dtype=float)
    if idx.size:
        author_flags[idx.astype(int)] = True

    return SessionEMG(
        subject=sub, session=ses, n_epochs=n, condition=condition,
        power_exg7=p7, power_exg8=p8,
        threshold_7=float(thr7), threshold_8=float(thr8),
        exceeds=(p8 > thr8) | (p7 > thr7),
        author_flags=author_flags,
    )


# ── validation and dataset-wide application ─────────────────────────────────

@dataclass
class EMGControlResult:
    sessions: List[SessionEMG] = field(default_factory=list)

    def validate_against_report(self, strict: bool = True) -> Dict[str, object]:
        """
        Assert our recomputation reproduces the authors' shipped flags.

        The comparison is restricted to cond1 and cond2 because cond0 is
        exactly what they never scored — there is no ground truth there, which
        is the whole reason this module exists.

        Raises when `strict` and any session disagrees. A near-miss is not good
        enough: if we cannot reproduce the criterion where it was run, we have
        no business quoting a cond0 flag rate derived from it.
        """
        rows, n_mismatch = [], 0
        for s in self.sessions:
            ours = s.our_flags_non_pronounced
            theirs = s.author_flags
            agree = int((ours == theirs).sum())
            fp = int((ours & ~theirs).sum())
            fn = int((~ours & theirs).sum())
            n_mismatch += fp + fn
            rows.append({"subject": s.subject, "session": s.session,
                         "n": s.n_epochs, "agree": agree,
                         "ours": int(ours.sum()), "theirs": int(theirs.sum()),
                         "false_pos": fp, "false_neg": fn})
        out = {"n_sessions": len(self.sessions),
               "n_mismatch": n_mismatch,
               "n_author_flags": int(sum(s.author_flags.sum() for s in self.sessions)),
               "n_our_flags_non_pronounced": int(
                   sum(s.our_flags_non_pronounced.sum() for s in self.sessions)),
               "per_session": rows}
        if strict and n_mismatch:
            bad = [r for r in rows if r["false_pos"] or r["false_neg"]]
            raise AssertionError(
                f"EMG criterion reproduction FAILED: {n_mismatch} trial "
                f"disagreements across {len(bad)} session(s), e.g. {bad[:3]}. "
                f"Do not apply this criterion to cond0 until it reproduces "
                f"the authors' flags exactly.")
        return out

    def flag_rate_by_condition(self) -> Dict[int, Dict[str, float]]:
        """Our criterion's flag rate per condition, cond0 INCLUDED."""
        out: Dict[int, Dict[str, float]] = {}
        for code in (0, 1, 2):
            n = flagged = 0
            for s in self.sessions:
                sel = s.condition == code
                n += int(sel.sum())
                flagged += int((s.exceeds & sel).sum())
            out[code] = {"n": n, "flagged": flagged,
                         "rate": flagged / n if n else float("nan")}
        return out

    def flags_by_trial_index(self) -> Dict[Tuple[str, str, int], bool]:
        """(subject, session, epoch index) -> our flag, for joining to a cache."""
        out = {}
        for s in self.sessions:
            ses_num = str(int(s.session.replace("ses-", "")))
            for i in range(s.n_epochs):
                out[(s.subject, ses_num, i)] = bool(s.exceeds[i])
        return out


def run_emg_control(deriv: Path = DEFAULT_DERIV,
                    subjects: Optional[Sequence[str]] = None,
                    verbose: bool = True) -> EMGControlResult:
    """Recompute the authors' EMG criterion over every local session."""
    deriv = Path(deriv)
    if subjects is None:
        subjects = sorted(p.name for p in deriv.glob("sub-*") if p.is_dir())

    res = EMGControlResult()
    for sub in subjects:
        for ses in sorted(p.name for p in (deriv / sub).glob("ses-*") if p.is_dir()):
            if not (deriv / sub / ses / f"{sub}_{ses}_exg-epo.fif").exists():
                if verbose:
                    print(f"  {sub} {ses}: no exg-epo.fif — skipping")
                continue
            s = compute_session_emg(deriv, sub, ses)
            res.sessions.append(s)
            if verbose:
                print(f"  {sub} {ses}: ours(non-pron)="
                      f"{int(s.our_flags_non_pronounced.sum()):3d} "
                      f"theirs={int(s.author_flags.sum()):3d} "
                      f"cond0_flagged={int((s.exceeds & (s.condition == 0)).sum()):3d}"
                      f"/{int((s.condition == 0).sum()):3d}", flush=True)
    return res
