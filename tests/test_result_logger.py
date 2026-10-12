"""
S0 STEPS 4 and 5 — provenance must actually be in the record, and the shuffle
control must judge the null by its mean rather than by one lucky draw.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from src.eval.shuffle_control import permute_within_subject, run_shuffle_control
from src.utils.result_logger import INVALID, OK, ResultLogger, summary_row

# The 25 canonical fields the reconnaissance found 16 of unresolved, which is
# why every numeric column in the live report rendered as an em-dash.
REQUIRED = [
    "run_id", "timestamp", "status", "git_sha", "dirty_worktree", "device",
    "wall_clock_s", "model", "dataset", "protocol", "task", "n_classes",
    "chance", "seed", "cache", "cache_sha256", "split_hash", "alignment_mode",
    "normalization_mode", "uses_target_unlabelled", "leakage_free",
    "accuracy", "acc_std", "macro_f1", "n_train", "n_val", "n_test",
    "per_subject_accuracy",
]


@pytest.fixture
def written_run(tmp_path, monkeypatch):
    import src.utils.result_logger as rl
    monkeypatch.setattr(rl, "LOG_ROOT", tmp_path)

    logger = rl.ResultLogger(
        model="eegnet", dataset="ds003626", protocol="LOSO", task="4class",
        class_names=["a", "b"], config={"cache": "k", "epochs": 3},
        val_source="held-out training subjects (GroupShuffleSplit)",
        seed=42, device="mps", cache="k", cache_sha256="f" * 64,
        task_name="ds003626_inner_axis")
    for i, sub in enumerate(["sub-01", "sub-02"]):
        logger.add_fold(sub, [0, 1, 0, 1], [0, 1, 1, 1],
                        split_hash=f"{i:064x}", n_train=100, n_val=20)
    path = logger.write(verbose=False)
    return json.loads(path.read_text()), tmp_path


def test_every_canonical_provenance_field_is_present_and_non_null(written_run):
    detail, _ = written_run
    for field in REQUIRED:
        assert field in detail, f"missing provenance field {field!r}"
        assert detail[field] is not None, f"{field!r} is null"


def test_git_sha_is_a_real_sha_not_the_not_a_git_repo_placeholder(written_run):
    detail, _ = written_run
    assert detail["git_sha"] != "not-a-git-repo"
    assert len(detail["git_sha"]) == 40
    assert isinstance(detail["dirty_worktree"], bool)


def test_n_test_and_per_subject_accuracy_are_at_the_top_level(written_run):
    # Both were reachable only inside `folds` before S0, so the significance
    # threshold and the group-level test could not be computed by a reader.
    detail, _ = written_run
    assert detail["n_test"] == 8
    assert detail["n_train"] == 200
    assert detail["per_subject_accuracy"] == [0.75, 0.75]
    assert detail["per_subject"] == {"sub-01": 0.75, "sub-02": 0.75}


def test_summary_v2_is_written_and_summary_csv_is_not(written_run):
    _, tmp_path = written_run
    assert (tmp_path / "summary_v2.csv").exists()
    assert not (tmp_path / "summary.csv").exists()
    # encoding="utf-8" on BOTH sides or this silently mojibakes. The banner
    # contains an em-dash; append_summary_row now writes UTF-8 explicitly
    # (matching the real result_logs/summary_v2.csv, which is UTF-8 end to end
    # because it was created on macOS). A bare read_text() here would decode
    # those bytes as cp1252 on Windows and compare "â€”" against "—".
    text = (tmp_path / "summary_v2.csv").read_text(encoding="utf-8")
    assert text.startswith("# summary_v2.csv — supersedes summary.csv")


def test_summary_row_handles_a_pre_s0_run_without_inventing_values():
    legacy = {
        "run_id": "old", "timestamp": "t", "model": "eegnet",
        "dataset": "inner_speech", "protocol": "LOSO", "task": "4class",
        "n_classes": 4, "chance": 0.25,
        "aggregate": {"accuracy_mean": 0.244, "accuracy_std": 0.03,
                      "macro_f1_mean": 0.18, "macro_f1_std": 0.04},
        "folds": [{"fold_id": "sub-01", "n_test": 100, "accuracy": 0.24}],
        "config": {"epochs": 100},
    }
    row = summary_row(legacy)
    assert row["accuracy"] == 0.244
    assert row["n_test"] == 100
    # Blank means "this run predates the field", never a fabricated zero.
    assert row["split_hash"] == ""
    assert row["cache_sha256"] == ""
    assert row["status"] == OK


# ── the git-provenance gate ─────────────────────────────────────────────────
#
# PROTOCOL.md invariant 7 requires a git SHA in every run JSON, and result_logs/
# is append-only — so a run written without git resolvable records
# "not-a-git-repo" permanently and cannot be repaired. On Windows this is not
# hypothetical: a freshly installed CLI is not on PATH in already-open shells,
# which has bitten this project three times. The gate turns an unrepairable
# silent corruption into a loud failure BEFORE the compute starts.

def _logger(tmp_path, monkeypatch, **kw):
    import src.utils.result_logger as rl
    monkeypatch.setattr(rl, "LOG_ROOT", tmp_path)
    return rl.ResultLogger(
        model="m", dataset="d", protocol="LOSO", task="t",
        class_names=["a", "b"], config={}, val_source="v", seed=1,
        device="cpu", **kw)


def test_logger_refuses_to_start_when_git_is_unresolvable(tmp_path, monkeypatch):
    import src.utils.result_logger as rl
    monkeypatch.setattr(rl, "_git", lambda *a: None)
    with pytest.raises(RuntimeError) as exc:
        _logger(tmp_path, monkeypatch)
    msg = str(exc.value)
    assert "PATH" in msg, "the message must name the actual cause"
    assert "append-only" in msg


def test_require_git_false_is_an_explicit_escape_hatch(tmp_path, monkeypatch):
    import src.utils.result_logger as rl
    monkeypatch.setattr(rl, "_git", lambda *a: None)
    logger = _logger(tmp_path, monkeypatch, require_git=False)
    logger.add_fold("s", [0, 1], [0, 1], split_hash="x", n_train=1, n_val=1)
    detail = json.loads(logger.write(verbose=False).read_text(encoding="utf-8"))
    # It still records the placeholder honestly rather than inventing a SHA.
    assert detail["git_sha"] == "not-a-git-repo"


def test_git_sha_is_captured_at_construction_not_at_write(tmp_path, monkeypatch):
    """
    A long run must record the SHA of the code that RAN, not of whatever is
    checked out hours later when the JSON is written. The 16,330 s cell in S17
    is exactly the case: a commit landing mid-run would otherwise mislabel it.
    """
    import src.utils.result_logger as rl
    sha_a, sha_b = "a" * 40, "b" * 40
    monkeypatch.setattr(rl, "_git", lambda *a: sha_a)
    logger = _logger(tmp_path, monkeypatch)
    monkeypatch.setattr(rl, "_git", lambda *a: sha_b)   # a commit lands mid-run
    logger.add_fold("s", [0, 1], [0, 1], split_hash="x", n_train=1, n_val=1)
    detail = json.loads(logger.write(verbose=False).read_text(encoding="utf-8"))
    assert detail["git_sha"] == sha_a


# ── shuffle control ─────────────────────────────────────────────────────────

def test_permutation_is_within_subject_and_preserves_class_balance():
    labels = np.array([0, 0, 1, 1, 0, 1, 1, 1])
    subjects = ["a"] * 4 + ["b"] * 4
    out = permute_within_subject(labels, subjects, np.random.default_rng(0))
    assert sorted(out[:4]) == sorted(labels[:4])
    assert sorted(out[4:]) == sorted(labels[4:])


def test_a_clean_null_with_a_strong_observed_value_is_OK():
    rng = np.random.default_rng(0)
    summary = run_shuffle_control(
        lambda perm, i: float(rng.normal(0.25, 0.02)),
        labels=np.array([0, 1] * 20), subjects=["a"] * 20 + ["b"] * 20,
        n_shuffle=200, observed=0.60, chance=0.25, progress=False)
    assert summary["verdict"] == OK
    assert summary["reasons"] == []
    assert abs(summary["null_mean"] - 0.25) < 0.01


def test_one_lucky_draw_above_threshold_does_not_invalidate_a_run():
    # The historical shuffle run 20260721_111305 sat at 0.2803 against a 0.272
    # threshold. Under a clean pipeline roughly 5% of draws do that. Reading it
    # as a defect would have been wrong, and this is the test that says so.
    rng = np.random.default_rng(1)
    draws = list(rng.normal(0.25, 0.02, 199)) + [0.2803]
    it = iter(draws)
    summary = run_shuffle_control(
        lambda perm, i: next(it),
        labels=np.array([0, 1] * 20), subjects=["a"] * 40,
        n_shuffle=200, observed=0.40, chance=0.25, progress=False)
    assert summary["verdict"] == OK
    assert summary["null_mean_above_chance"] is False


def test_a_null_below_chance_is_flagged_but_never_invalidates_a_run():
    """
    Measured in S17: within-subject 5-fold nulls land BELOW chance, because
    permuting a subject's labels trains that subject's own folds on actively
    misleading labels. The flag exists so `p_empirical` is not misread as a
    test against chance there — it is not a defect and must not invalidate.
    """
    # Spread matters: the flag uses the same 2-SE rule as its above-chance
    # twin, so a variance-free fixture would leave both undefined.
    rng = np.random.default_rng(4)
    summary = run_shuffle_control(
        lambda perm, i: float(rng.normal(0.062, 0.012)),   # the S17 v2_emg null
        labels=np.array([0, 1] * 20), subjects=["a"] * 40,
        n_shuffle=50, observed=0.1369, chance=0.1429, progress=False)
    assert summary["null_mean_below_chance"] is True
    assert summary["null_mean_above_chance"] is False
    assert summary["verdict"] == OK
    # The concrete S17 case: observed sits BELOW chance yet clears its own null.
    assert summary["observed"] < summary["chance"]
    assert summary["p_empirical"] < 0.05


def test_a_well_behaved_null_is_not_flagged_as_below_chance():
    rng = np.random.default_rng(3)
    summary = run_shuffle_control(
        lambda perm, i: float(rng.normal(0.1429, 0.01)),
        labels=np.array([0, 1] * 20), subjects=["a"] * 40,
        n_shuffle=200, observed=0.30, chance=0.1429, progress=False)
    assert summary["null_mean_below_chance"] is False


def test_a_null_whose_mean_sits_above_chance_marks_the_run_INVALID():
    summary = run_shuffle_control(
        lambda perm, i: 0.40,                       # pipeline manufactures signal
        labels=np.array([0, 1] * 20), subjects=["a"] * 40,
        n_shuffle=50, observed=0.95, chance=0.25, progress=False)
    assert summary["verdict"] == INVALID
    assert any("permuted labels" in r for r in summary["reasons"])


def test_an_observed_value_inside_its_own_null_marks_the_run_INVALID():
    rng = np.random.default_rng(2)
    summary = run_shuffle_control(
        lambda perm, i: float(rng.normal(0.25, 0.02)),
        labels=np.array([0, 1] * 20), subjects=["a"] * 40,
        n_shuffle=200, observed=0.252, chance=0.25, progress=False)
    assert summary["verdict"] == INVALID
    assert any("95th percentile" in r for r in summary["reasons"])
    # ...but for the right reason: the null itself is clean.
    assert summary["null_mean_above_chance"] is False


def test_shuffle_control_verdict_propagates_to_run_status(tmp_path, monkeypatch):
    import src.utils.result_logger as rl
    monkeypatch.setattr(rl, "LOG_ROOT", tmp_path)
    logger = rl.ResultLogger(
        model="m", dataset="d", protocol="LOSO", task="t",
        class_names=["a", "b"], config={}, val_source="v", seed=1, device="cpu")
    logger.add_fold("sub-01", [0, 1], [0, 1], split_hash="x", n_train=1, n_val=1)
    logger.set_shuffle_control({"verdict": INVALID, "reasons": ["because"],
                                "null_mean": 0.4, "null_p95": 0.5,
                                "p_empirical": 0.9})
    detail = json.loads(logger.write(verbose=False).read_text())
    assert detail["status"] == INVALID
    assert detail["shuffle_control"]["reasons"] == ["because"]
