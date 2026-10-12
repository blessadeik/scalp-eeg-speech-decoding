"""
The single source of truth for evaluation splits.

Nothing else in this repo may construct a split. The point is not tidiness: it
is that leakage becomes structurally impossible rather than something we audit
after the fact. Every generator here returns index arrays plus a metadata dict,
and every trainer calls `assert_split_valid` unconditionally immediately before
its first optimizer step. `assert_split_valid` RAISES. It never warns.

Two generalization axes
-----------------------
Subjects is the axis everyone reports. The second axis differs by dataset and
is what separates "learned the feature" from "memorised the prompts":

    ds003626  condition  — inner / pronounced / visualized, same subjects,
                           same electrodes, same four direction words
    KaraOne   prompt     — 11 prompts built as phonological minimal pairs

Both axes, and their composition with LOSO, are here so that protocols.py is
complete before it is frozen (PROTOCOL.md invariant 8).

Determinism note
----------------
The LOSO / within-subject generators reproduce, bit for bit, the splits the
pre-refactor trainers produced: same sklearn splitter, same seed, same row
ordering, same integer group codes. That equivalence is asserted by
tests/test_split_parity.py against result_logs/s0_legacy_splits.json, captured
from the unmodified code before this module existed. Changing the splitter call
order or the group encoding here will break it, which is the intended alarm.
"""
from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.model_selection import (
    GroupShuffleSplit, StratifiedKFold, StratifiedShuffleSplit,
)

SEED = 42

# Protocol names. These are recorded in every run JSON and select which
# invariants assert_split_valid enforces, so they are part of the contract.
LOSO = "LOSO"
LOSSO = "LOSSO"
LEAVE_ONE_BLOCK_OUT = "leave_one_block_out"
WITHIN_SUBJECT_KFOLD = "within_subject_kfold"
WITHIN_SESSION = "within_session"
SC_LOSO = "SC-LOSO"
LOCO = "leave_one_condition_out"
LOPO = "leave_one_prompt_out"
LOSO_X_LOCO = "LOSO+leave_one_condition_out"
LOSO_X_LOPO = "LOSO+leave_one_prompt_out"

_SUBJECT_DISJOINT = {LOSO, SC_LOSO, LOSO_X_LOCO, LOSO_X_LOPO}
_SESSION_DISJOINT = {LOSSO}
_CONDITION_DISJOINT = {LOCO, LOSO_X_LOCO}
_PROMPT_DISJOINT = {LOPO, LOSO_X_LOPO}

Split = Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]


# ── the trial identity ──────────────────────────────────────────────────────

@dataclass(frozen=True)
class TrialIndex:
    """
    One trial's identity, independent of any task or model.

    `uid` is what splits are validated against. It is built from provenance
    (which recording, which trial in it) and never from anything a task
    chooses, so the same trial keeps the same uid across every experiment in
    the project. That is what makes `set(train) & set(test) == set()` a
    meaningful assertion rather than a tautology.

    `label` is the raw cached event code. `prompt` is the stimulus. They are
    separate on purpose: tasks remap labels freely (a +/-nasal contrast relabels
    four prompts to 1 and seven to 0), but the prompt axis must stay fixed or
    leave-one-prompt-out means nothing.

    `trial_index` is the trial's position in the SOURCE recording, not its row
    in whatever array is currently loaded. For ds003626 it is the events.dat
    row, which is also the epoch index in eeg-epo.fif and the index the
    authors' EMG rejection record is keyed by. `row` carries the array position
    separately and is excluded from `uid`.
    """
    dataset: str
    subject: str
    session: str
    trial_index: int
    condition: str
    prompt: str
    label: int
    window: str
    emg_flag: int = 0          # 1 flagged, 0 not flagged, -1 no record exists
    row: int = -1              # position in the currently loaded arrays

    @property
    def uid(self) -> str:
        return (f"{self.dataset}|{self.subject}|{self.session}|"
                f"{self.trial_index}|{self.condition}|{self.prompt}")

    @property
    def subject_session(self) -> str:
        return f"{self.subject}|{self.session}"


def subset(trials: Sequence[TrialIndex], idx: Sequence[int]) -> List[TrialIndex]:
    """Select trials by position. The obvious helper, written once."""
    return [trials[int(i)] for i in idx]


# ── hashing ─────────────────────────────────────────────────────────────────

def split_hash(train: Sequence[TrialIndex],
               val: Sequence[TrialIndex],
               test: Sequence[TrialIndex]) -> str:
    """
    SHA256 over the sorted uid lists of the three sets.

    This — not accuracy — is the primary regression test for any change to the
    split machinery. A refactor that quietly draws a different validation
    subject can still land inside the MPS noise floor and look like success;
    it cannot produce the same hash.
    """
    h = hashlib.sha256()
    for name, group in (("train", train), ("val", val), ("test", test)):
        h.update(name.encode())
        h.update(b"\x00")
        for uid in sorted(t.uid for t in group):
            h.update(uid.encode())
            h.update(b"\x00")
        h.update(b"\x01")
    return h.hexdigest()


# ── validation ──────────────────────────────────────────────────────────────

class SplitError(AssertionError):
    """A split violates an invariant. Always fatal — never downgraded."""


def assert_split_valid(train: Sequence[TrialIndex],
                       val: Sequence[TrialIndex],
                       test: Sequence[TrialIndex],
                       protocol: str,
                       label_fn: Optional[Callable[[TrialIndex], int]] = None,
                       require_val: bool = True) -> None:
    """
    Raise SplitError if this split violates any invariant for `protocol`.

    Call it unconditionally, in every trainer, immediately before the first
    optimizer step. `label_fn` supplies the task's class for a trial when the
    task remaps labels; it defaults to the raw cached event code.

    `require_val` exists only for classical models that perform no model
    selection at all (train_riemann.py fits once and scores once). Those pass
    an empty val set honestly rather than carving one they will not read.
    """
    label_of = label_fn or (lambda t: t.label)

    if not train:
        raise SplitError(f"{protocol}: train set is empty")
    if not test:
        raise SplitError(f"{protocol}: test set is empty")
    if require_val and not val:
        raise SplitError(
            f"{protocol}: val set is empty — model selection would have "
            f"nowhere to draw its signal from but the test set")

    # 1. no uid in more than one set
    u_tr = {t.uid for t in train}
    u_va = {t.uid for t in val}
    u_te = {t.uid for t in test}
    for a_name, a, b_name, b in (("train", u_tr, "val", u_va),
                                 ("train", u_tr, "test", u_te),
                                 ("val", u_va, "test", u_te)):
        overlap = a & b
        if overlap:
            raise SplitError(
                f"{protocol}: {len(overlap)} uid(s) appear in both {a_name} "
                f"and {b_name}, e.g. {sorted(overlap)[:3]}")

    # Duplicate uids WITHIN a set are also a defect: it means two rows claim to
    # be the same trial, so uid no longer identifies a trial.
    for name, group in (("train", train), ("val", val), ("test", test)):
        if len({t.uid for t in group}) != len(group):
            raise SplitError(
                f"{protocol}: {name} contains duplicate uids — uid does not "
                f"identify a trial in this cache")

    # 2. group disjointness on whichever axes this protocol claims
    if protocol in _SUBJECT_DISJOINT:
        s_te = {t.subject for t in test}
        s_trva = {t.subject for t in train} | {t.subject for t in val}
        # SC-LOSO deliberately moves labelled target trials into train, so the
        # test subject IS expected in train there — but never in val, which is
        # what selects the model.
        if protocol == SC_LOSO:
            bad = s_te & {t.subject for t in val}
            if bad:
                raise SplitError(
                    f"{protocol}: target subject(s) {sorted(bad)} appear in "
                    f"val; calibration trials may enter train, never selection")
        elif s_te & s_trva:
            raise SplitError(
                f"{protocol}: subject(s) {sorted(s_te & s_trva)} are in both "
                f"the test set and train/val")

    if protocol in _SESSION_DISJOINT:
        k_te = {t.subject_session for t in test}
        k_trva = {t.subject_session for t in train} | {t.subject_session for t in val}
        if k_te & k_trva:
            raise SplitError(
                f"{protocol}: session(s) {sorted(k_te & k_trva)} are in both "
                f"the test set and train/val")

    if protocol in _CONDITION_DISJOINT:
        c_te = {t.condition for t in test}
        c_trva = {t.condition for t in train} | {t.condition for t in val}
        if c_te & c_trva:
            raise SplitError(
                f"{protocol}: condition(s) {sorted(c_te & c_trva)} are in both "
                f"the test set and train/val")

    if protocol in _PROMPT_DISJOINT:
        p_te = {t.prompt for t in test}
        p_trva = {t.prompt for t in train} | {t.prompt for t in val}
        if p_te & p_trva:
            raise SplitError(
                f"{protocol}: prompt(s) {sorted(p_te & p_trva)} are in both "
                f"the test set and train/val — the model has seen the prompt "
                f"it is being tested on")

    # 3. every class in test must be learnable from train
    y_tr = {label_of(t) for t in train}
    y_te = {label_of(t) for t in test}
    missing = y_te - y_tr
    if missing:
        raise SplitError(
            f"{protocol}: class(es) {sorted(missing)} appear in test but not "
            f"in train — they cannot be predicted and the metric is not "
            f"interpretable")

    # 4. a single-class test set cannot be scored at all. This is the failure
    #    mode leave-one-prompt-out walks into by default: holding out one
    #    prompt from a binary phonological contrast leaves only one side.
    if len(y_te) < 2 and protocol in _PROMPT_DISJOINT:
        raise SplitError(
            f"{protocol}: test set contains a single class {sorted(y_te)}. At "
            f"least one prompt from EACH side of the contrast must be held "
            f"out — see valid_prompt_holdouts()")

    # 5. under LOSO the validation set must span at least 2 training subjects.
    #    GroupShuffleSplit(test_size=0.2) over 9 subjects yields about 2, and
    #    nothing previously checked that it had not yielded 1.
    if protocol in _SUBJECT_DISJOINT and val:
        n_val_subjects = len({t.subject for t in val})
        if n_val_subjects < 2:
            raise SplitError(
                f"{protocol}: validation set spans only {n_val_subjects} "
                f"subject(s); model selection would be tuned to one person")


# ── internal helpers ────────────────────────────────────────────────────────

def _subject_codes(trials: Sequence[TrialIndex]) -> Tuple[np.ndarray, List[str]]:
    """
    Integer group codes, ordered by sorted subject name.

    The pre-refactor trainers passed the cache's subject-enumeration index to
    GroupShuffleSplit. The cache enumerates `sorted(dir.glob("sub*.npz"))`, so
    that index is the alphabetical rank — reproduced here from the names, which
    is why parity holds without the caller threading the cache order through.
    """
    names = sorted({t.subject for t in trials})
    rank = {s: i for i, s in enumerate(names)}
    return np.array([rank[t.subject] for t in trials], dtype=np.int64), names


def _val_from_training_subjects(rows: np.ndarray, codes: np.ndarray,
                                labels: np.ndarray, val_frac: float,
                                seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """GroupShuffleSplit over training subjects — never the test subject."""
    gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    tr_i, va_i = next(gss.split(np.zeros(len(rows)), labels, codes))
    return rows[tr_i], rows[va_i]


def _stratified_val(rows: np.ndarray, labels: np.ndarray,
                    val_frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    tr_i, va_i = next(sss.split(np.zeros(len(rows)), labels))
    return rows[tr_i], rows[va_i]


# ── split generators ────────────────────────────────────────────────────────

def loso(trials: Sequence[TrialIndex], seed: int = SEED,
         val_frac: float = 0.2) -> Iterator[Split]:
    """
    Leave one subject out. Validation is drawn from the TRAINING subjects by
    GroupShuffleSplit, so val subjects, train subjects and the test subject are
    three disjoint sets.
    """
    codes, names = _subject_codes(trials)
    labels = np.array([t.label for t in trials])
    for code in np.unique(codes):
        te_rows = np.flatnonzero(codes == code)
        tr_rows = np.flatnonzero(codes != code)
        train, val = _val_from_training_subjects(
            tr_rows, codes[tr_rows], labels[tr_rows], val_frac, seed)
        yield train, val, te_rows, {
            "protocol": LOSO, "fold_id": names[code],
            "test_subject": names[code], "seed": seed, "val_frac": val_frac,
        }


def losso(trials: Sequence[TrialIndex], seed: int = SEED,
          val_frac: float = 0.2) -> Iterator[Split]:
    """
    Leave one SESSION out, within subject — the honest within-subject ceiling.

    Pooling a subject's sessions into one k-fold puts trials sharing electrode
    placement, impedance, drift and arousal on both sides of the split. That is
    the session leakage stage S5 exists to quantify; this is its replacement.

    Validation is a stratified fraction of the subject's REMAINING sessions.
    Val therefore shares sessions with train, which is fine — the invariant is
    that no selection signal comes from TEST, and the held-out session appears
    in neither train nor val.
    """
    by_sub: Dict[str, List[int]] = {}
    for i, t in enumerate(trials):
        by_sub.setdefault(t.subject, []).append(i)

    for sub in sorted(by_sub):
        rows = np.array(by_sub[sub])
        sessions = sorted({trials[i].session for i in rows})
        if len(sessions) < 2:
            raise ValueError(
                f"losso: subject {sub} has {len(sessions)} session(s). This is "
                f"a single-session dataset — use within_session() for KaraOne, "
                f"or the contiguous-block split S5 specifies for it.")
        for held in sessions:
            te = np.array([i for i in rows if trials[i].session == held])
            rest = np.array([i for i in rows if trials[i].session != held])
            labels = np.array([trials[i].label for i in rest])
            train, val = _stratified_val(rest, labels, val_frac, seed)
            yield train, val, te, {
                "protocol": LOSSO, "fold_id": f"{sub}/ses-{held}",
                "test_subject": sub, "held_out_session": held,
                "seed": seed, "val_frac": val_frac,
            }


def leave_one_block_out(trials: Sequence[TrialIndex], seed: int = SEED,
                        n_blocks: int = 3, val_frac: float = 0.2,
                        ignore_session_boundaries: bool = False,
                        pool_subjects: bool = False) -> Iterator[Split]:
    """
    Leave one CONTIGUOUS BLOCK out, within subject — the ceiling for a
    SINGLE-SESSION corpus.

    Added 2026-08-21 (S5). `losso()` above raises on a single-session dataset
    and directs the caller here by name; this is the generator that message
    always referred to and that had never been written.

    WHAT IT CONTROLS, AND WHAT IT DOES NOT
    --------------------------------------
    It does NOT control electrode placement or impedance, which are fixed
    within a session — only `losso()` controls those, and where a corpus has
    several sessions `losso()` is strictly stronger and must be used instead.

    It DOES control **within-session drift**. Impedance, arousal, fatigue and
    slow DC offset all vary through a recording, so a stratified k-fold over a
    subject's pooled trials lets a decoder answer "which part of the session is
    this" and collect that as accuracy. Holding out a contiguous run removes
    that route.

    That distinction is not hypothetical here. S18 measured 4-repetition
    run-order clusters in BCIC2020-3, and BCIC2020-3 is where this project's one
    unresolved within-subject positive lives — so its 5-fold ceiling is
    optimistic in precisely the way that matters, and S2B's ordering gate needs
    a ceiling that is not.

    Blocks are cut on `trial_index`, i.e. ACQUISITION order, not on row order in
    the cache: a cache built by concatenating per-subject files is already
    grouped by subject, but nothing guarantees it preserves acquisition order
    within a subject, and a block cut on the wrong axis would silently be a
    random split wearing this protocol's name.

    `ignore_session_boundaries` — READ BEFORE SETTING IT
    ----------------------------------------------------
    By default this raises on a multi-session subject, because `losso()` is
    available there and is strictly stronger, and block-splitting instead would
    report a session-leaky number under a name that implies drift control.

    The one legitimate use is a corpus whose `session` axis is a DATA PARTITION
    rather than a recording day, where holding a partition out produces folds
    so unequal that the result is dominated by the smallest training set.
    BCIC2020-3 is exactly that: its three "sessions" are the competition's
    300/50/50 train/val/test split, so leave-one-session-out trains on 100
    trials for the fold that supplies 300 of the 400 test trials, while the
    other two folds train on 350.

    Setting this flag does NOT make the block split a session control. It makes
    it a BALANCED drift control that ignores the run axis, and the caller must
    report the stronger session-level result alongside it — never instead of
    it. `scripts/losso_ceiling.py` runs both for BCIC2020-3 for this reason.
    """
    by_sub: Dict[str, List[int]] = {}
    for i, t in enumerate(trials):
        by_sub.setdefault(t.subject, []).append(i)

    if not ignore_session_boundaries:
        for sub in sorted(by_sub):
            sessions = {trials[i].session for i in by_sub[sub]}
            if len(sessions) > 1:
                raise ValueError(
                    f"leave_one_block_out: subject {sub} has {len(sessions)} "
                    f"sessions. Use losso(), which holds out a whole session "
                    f"and is strictly stronger; block-splitting a "
                    f"multi-session corpus would report a session-leaky "
                    f"number under a name that implies drift control. If the "
                    f"session axis is a data PARTITION rather than a recording "
                    f"day, pass ignore_session_boundaries=True and report the "
                    f"session-level result alongside it.")

    blocks: Dict[str, List[np.ndarray]] = {}
    for sub in sorted(by_sub):
        rows = np.array(sorted(by_sub[sub],
                               key=lambda i: trials[i].trial_index))
        if len(rows) < n_blocks * 2:
            raise ValueError(
                f"leave_one_block_out: subject {sub} has {len(rows)} trials, "
                f"too few for {n_blocks} blocks with anything left to train "
                f"on. Lower n_blocks or use within_subject_kfold and say so.")
        # array_split, not reshape: the last block absorbs the remainder rather
        # than trials being dropped when the count is not divisible.
        blocks[sub] = list(np.array_split(rows, n_blocks))

    if not pool_subjects:
        for sub in sorted(blocks):
            rows = np.concatenate(blocks[sub])
            for b, te in enumerate(blocks[sub]):
                rest = np.array([i for i in rows if i not in set(te.tolist())])
                labels = np.array([trials[i].label for i in rest])
                train, val = _stratified_val(rest, labels, val_frac, seed)
                yield train, val, te, {
                    "protocol": LEAVE_ONE_BLOCK_OUT,
                    "fold_id": f"{sub}/block{b}",
                    "test_subject": sub, "held_out_block": b,
                    "n_blocks": n_blocks, "seed": seed, "val_frac": val_frac,
                }
        return

    # POOLED: hold block b out of EVERY subject at once, train on every
    # subject's remaining blocks. This is the shape the subject-identity probe
    # needs and no other generator produces it -- the probe trains ONE
    # classifier over all subjects, so a per-subject fold cannot serve it, and
    # a random k-fold would let within-session drift make subject identity
    # trivially recoverable and inflate exactly the number being measured.
    all_rows = np.concatenate([np.concatenate(v) for v in blocks.values()])
    for b in range(n_blocks):
        te = np.concatenate([blocks[s][b] for s in sorted(blocks)])
        te_set = set(te.tolist())
        rest = np.array([i for i in all_rows if i not in te_set])
        labels = np.array([trials[i].label for i in rest])
        train, val = _stratified_val(rest, labels, val_frac, seed)
        yield train, val, te, {
            "protocol": LEAVE_ONE_BLOCK_OUT,
            "fold_id": f"block{b}",
            "test_subject": "ALL", "held_out_block": b,
            "pool_subjects": True,
            "n_blocks": n_blocks, "seed": seed, "val_frac": val_frac,
        }


def within_session(trials: Sequence[TrialIndex], seed: int = SEED,
                   k: int = 5, val_frac: float = 0.2) -> Iterator[Split]:
    """Stratified k-fold INSIDE a single session. No session is ever pooled."""
    by_key: Dict[str, List[int]] = {}
    for i, t in enumerate(trials):
        by_key.setdefault(t.subject_session, []).append(i)

    for key in sorted(by_key):
        rows = np.array(by_key[key])
        labels = np.array([trials[i].label for i in rows])
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        for fold, (tr_i, te_i) in enumerate(skf.split(np.zeros(len(rows)), labels)):
            inner = rows[tr_i]
            train, val = _stratified_val(
                inner, labels[tr_i], val_frac, seed)
            yield train, val, rows[te_i], {
                "protocol": WITHIN_SESSION, "fold_id": f"{key}/fold{fold}",
                "test_subject": trials[rows[0]].subject,
                "seed": seed, "k": k, "val_frac": val_frac,
            }


def within_subject_kfold(trials: Sequence[TrialIndex], seed: int = SEED,
                         k: int = 5, val_frac: float = 0.2) -> Iterator[Split]:
    """
    Stratified k-fold over a subject's POOLED sessions.

    This is the legacy within-subject protocol and it is session-leaky for
    ds003626, which has 3 sessions per subject: folds mix sessions freely.
    It is kept because S5 reports it side by side with losso() under the
    labels "5-fold (pooled sessions, optimistic)" and "leave-one-session-out
    (honest)" — the difference between the two IS the measurement. Do not use
    it as a standalone ceiling.
    """
    codes, names = _subject_codes(trials)
    for code in np.unique(codes):
        rows = np.flatnonzero(codes == code)
        labels = np.array([trials[i].label for i in rows])
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        for fold, (tr_i, te_i) in enumerate(skf.split(np.zeros(len(rows)), labels)):
            inner = rows[tr_i]
            train, val = _stratified_val(inner, labels[tr_i], val_frac, seed)
            yield train, val, rows[te_i], {
                "protocol": WITHIN_SUBJECT_KFOLD,
                "fold_id": f"{names[code]}/fold{fold}",
                "test_subject": names[code], "seed": seed, "k": k,
                "val_frac": val_frac, "session_leaky": True,
            }


def sc_loso(trials: Sequence[TrialIndex], n_per_class: int, seed: int = SEED,
            val_frac: float = 0.2, draw: int = 0,
            calibration: str = "random") -> Iterator[Split]:
    """
    Subject-calibrated LOSO: LOSO plus `n_per_class` LABELLED trials from the
    target subject moved into train. The rest of the target's trials are test.

    This is the only protocol in which target labels may be used, and it must
    be named as such wherever it is reported (PROTOCOL.md invariant 3). It is a
    calibration-cost curve, not subject-independent performance.

    `draw` indexes the random draw of calibration trials so S8 can repeat each
    n over several draws without colliding seeds.

    `calibration` — WHICH TRIALS THE USER GIVES YOU, AND WHEN
    ---------------------------------------------------------
    "random" (default, and what every logged S8 run before 2026-08-21 used)
        Calibration trials are sampled from ANYWHERE in the target's session.
        Train and test are then temporally interleaved, so this measures a
        WITHIN-SUBJECT LEARNING CURVE: how accuracy grows with that subject's
        own labelled data, with no control on when it was recorded.

    "prefix"
        Calibration trials are the FIRST `n_per_class` of each class in
        acquisition order; test is everything after. This is what a clinic
        actually does — the user calibrates at the start of a session and
        decodes for the rest of it — and it is the only mode whose number
        supports a deployment claim.

    The two differ by however much within-session drift the corpus carries, and
    that is not negligible here: S5 measured 0.013-0.032 of drift leakage on
    BCIC2020-3 between a pooled 5-fold and a contiguous-block split. A "random"
    curve is therefore OPTIMISTIC as a calibration cost, and the gap between
    the two modes is itself the measurement of how optimistic.

    `draw` is a no-op under "prefix": the prefix is deterministic, so repeating
    it measures nothing.
    """
    if n_per_class < 0:
        raise ValueError("n_per_class must be >= 0")
    if calibration not in ("random", "prefix"):
        raise ValueError(f"calibration must be 'random' or 'prefix', "
                         f"got {calibration!r}")
    codes, names = _subject_codes(trials)
    labels = np.array([t.label for t in trials])
    rng = np.random.default_rng([seed, n_per_class, draw])

    for code in np.unique(codes):
        target = np.flatnonzero(codes == code)
        source = np.flatnonzero(codes != code)

        calib: List[int] = []
        for cls in np.unique(labels[target]):
            pool = target[labels[target] == cls]
            if n_per_class > len(pool):
                raise ValueError(
                    f"sc_loso: subject {names[code]} has {len(pool)} trials of "
                    f"class {cls}, fewer than the {n_per_class} requested")
            if calibration == "prefix":
                # ACQUISITION order, not row order in the cache — the same
                # distinction leave_one_block_out documents. A prefix cut on
                # the wrong axis is a random draw wearing a deployment label.
                ordered = sorted(pool.tolist(),
                                 key=lambda i: trials[i].trial_index)
                calib.extend(ordered[:n_per_class])
            else:
                calib.extend(
                    rng.choice(pool, size=n_per_class, replace=False).tolist())
        calib_set = set(calib)
        te = np.array([i for i in target if i not in calib_set])

        src_train, val = _val_from_training_subjects(
            source, codes[source], labels[source], val_frac, seed)
        train = np.sort(np.concatenate([src_train, np.array(calib, dtype=np.int64)])) \
            if calib else src_train

        yield train, val, te, {
            "protocol": SC_LOSO, "fold_id": names[code],
            "test_subject": names[code], "n_per_class": n_per_class,
            "draw": draw, "seed": seed, "val_frac": val_frac,
            "n_calibration_trials": len(calib),
            "uses_target_labels": n_per_class > 0,
            "calibration": calibration,
        }


def leave_one_condition_out(trials: Sequence[TrialIndex],
                            held_out_condition: str, seed: int = SEED,
                            val_frac: float = 0.2) -> Iterator[Split]:
    """
    ds003626's second axis: train on two conditions, test on the third.

    The decisive cell is train inner+pronounced -> test visualized. Visualized
    has no speech, so a decoder that transfers to it is decoding direction, not
    speech (docs/RESCUE_PLAN_v2.md S6B).

    Yields ONE split. Subjects are shared across conditions by design, so this
    is the seen-subject ceiling for the composed version below.
    """
    conditions = sorted({t.condition for t in trials})
    if held_out_condition not in conditions:
        raise ValueError(f"condition {held_out_condition!r} not in this cache "
                         f"(has {conditions})")
    if len(conditions) < 2:
        raise ValueError(
            f"leave_one_condition_out needs >=2 conditions, cache has "
            f"{conditions} — build a multi-condition cache first")

    te = np.array([i for i, t in enumerate(trials)
                   if t.condition == held_out_condition])
    rest = np.array([i for i, t in enumerate(trials)
                     if t.condition != held_out_condition])
    labels = np.array([trials[i].label for i in rest])
    train, val = _stratified_val(rest, labels, val_frac, seed)
    yield train, val, te, {
        "protocol": LOCO, "fold_id": f"held-out:{held_out_condition}",
        "held_out_condition": held_out_condition, "seed": seed,
        "val_frac": val_frac,
    }


def leave_one_prompt_out(trials: Sequence[TrialIndex],
                         held_out_prompts: Sequence[str],
                         label_fn: Callable[[TrialIndex], int],
                         seed: int = SEED,
                         val_frac: float = 0.2) -> Iterator[Split]:
    """
    KaraOne's second axis: train on some prompts, test on prompts never seen.

    Above chance on unseen prompts means the model learned the phonological
    FEATURE rather than prompt identity. That is the strongest positive claim
    available in this project, so the failure mode has to be closed off: for a
    binary contrast, holding out one prompt leaves a single-class test set,
    which cannot be scored. At least one prompt from each side is required and
    this raises otherwise.
    """
    held = set(held_out_prompts)
    present = {t.prompt for t in trials}
    unknown = held - present
    if unknown:
        raise ValueError(f"prompt(s) {sorted(unknown)} are not in this cache "
                         f"(has {sorted(present)})")

    te = np.array([i for i, t in enumerate(trials) if t.prompt in held])
    rest = np.array([i for i, t in enumerate(trials) if t.prompt not in held])
    if len(te) == 0 or len(rest) == 0:
        raise ValueError(f"held-out prompts {sorted(held)} leave one side empty")

    te_classes = {label_fn(trials[i]) for i in te}
    if len(te_classes) < 2:
        raise ValueError(
            f"held-out prompts {sorted(held)} yield a single-class test set "
            f"({sorted(te_classes)}). Hold out at least one prompt from EACH "
            f"side of the contrast — see valid_prompt_holdouts().")

    labels = np.array([label_fn(trials[i]) for i in rest])
    train, val = _stratified_val(rest, labels, val_frac, seed)
    yield train, val, te, {
        "protocol": LOPO, "fold_id": "held-out:" + "+".join(sorted(held)),
        "held_out_prompts": sorted(held), "seed": seed, "val_frac": val_frac,
    }


def loso_x_condition(trials: Sequence[TrialIndex], held_out_condition: str,
                     seed: int = SEED, val_frac: float = 0.2) -> Iterator[Split]:
    """Unseen subject AND unseen condition — the actual target cell for S6B."""
    codes, names = _subject_codes(trials)
    for code in np.unique(codes):
        te = np.array([i for i, t in enumerate(trials)
                       if codes[i] == code and t.condition == held_out_condition])
        rest = np.array([i for i, t in enumerate(trials)
                         if codes[i] != code and t.condition != held_out_condition])
        if len(te) == 0 or len(rest) == 0:
            continue
        labels = np.array([trials[i].label for i in rest])
        train, val = _val_from_training_subjects(
            rest, codes[rest], labels, val_frac, seed)
        yield train, val, te, {
            "protocol": LOSO_X_LOCO, "fold_id": f"{names[code]}/-{held_out_condition}",
            "test_subject": names[code], "held_out_condition": held_out_condition,
            "seed": seed, "val_frac": val_frac,
        }


def loso_x_prompt(trials: Sequence[TrialIndex], held_out_prompts: Sequence[str],
                  label_fn: Callable[[TrialIndex], int], seed: int = SEED,
                  val_frac: float = 0.2) -> Iterator[Split]:
    """Unseen subject AND unseen prompt — the actual target cell for S6B."""
    held = set(held_out_prompts)
    codes, names = _subject_codes(trials)
    for code in np.unique(codes):
        te = np.array([i for i, t in enumerate(trials)
                       if codes[i] == code and t.prompt in held])
        rest = np.array([i for i, t in enumerate(trials)
                         if codes[i] != code and t.prompt not in held])
        if len(te) == 0 or len(rest) == 0:
            continue
        if len({label_fn(trials[i]) for i in te}) < 2:
            raise ValueError(
                f"held-out prompts {sorted(held)} yield a single-class test "
                f"set for {names[code]} — see valid_prompt_holdouts()")
        labels = np.array([label_fn(trials[i]) for i in rest])
        train, val = _val_from_training_subjects(
            rest, codes[rest], labels, val_frac, seed)
        yield train, val, te, {
            "protocol": LOSO_X_LOPO,
            "fold_id": f"{names[code]}/-" + "+".join(sorted(held)),
            "test_subject": names[code], "held_out_prompts": sorted(held),
            "seed": seed, "val_frac": val_frac,
        }


# ── hold-out enumeration ────────────────────────────────────────────────────

def valid_prompt_holdouts(label_map: Dict[str, int],
                          n_per_side: int = 1) -> List[Tuple[str, ...]]:
    """
    Every hold-out combination that leaves a scorable test set.

    Takes exactly `n_per_side` prompts from each class of `label_map`, so the
    test set always contains all classes, and requires at least one prompt per
    class to remain in train. Returned sorted for reproducibility.
    """
    by_class: Dict[int, List[str]] = {}
    for prompt, cls in label_map.items():
        by_class.setdefault(cls, []).append(prompt)

    for cls, prompts in by_class.items():
        if len(prompts) <= n_per_side:
            return []  # holding out n would leave that class untrainable

    per_class = [sorted(itertools.combinations(sorted(prompts), n_per_side))
                 for _, prompts in sorted(by_class.items())]
    out = []
    for combo in itertools.product(*per_class):
        out.append(tuple(sorted(p for group in combo for p in group)))
    return sorted(set(out))
