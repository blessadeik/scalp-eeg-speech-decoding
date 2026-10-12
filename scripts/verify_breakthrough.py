#!/usr/bin/env python3
"""
S2B — one command that decides whether a good number is real.

    python scripts/verify_breakthrough.py --run_id <id>
    python scripts/verify_breakthrough.py --run_id <id> --n_perm 1000
    python scripts/verify_breakthrough.py --run_id <id> --gates 1,2,5,7

PROTOCOL.md's tripwire section says a trigger shifts the burden of proof. This is
what it shifts to. `/verify` has been a listed skill that could not run for the
whole project because this file did not exist.

WHAT IT PRODUCES
    result_logs/verification/<run_id>.md     the audit trail, FAILs first
    result_logs/verification/<run_id>.json   the same, machine-readable
    figures/verification_<run_id>.png        the panel a reviewer will ask for

THE RULES, restated here because they are what make the output worth anything:
  - an exception in a gate is a FAIL, never a PASS
  - a skipped gate is INCONCLUSIVE and is named as skipped
  - FAILs are reported first and are not softened
  - VERIFIED is stated just as plainly as ARTIFACT; a battery that can only
    ever condemn is useless, which is why the test suite carries a
    synthetic-signal fixture that must come back VERIFIED

It does NOT modify the run being audited. The verification record references it
by run_id, per the append-only rule.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.verification import (ARTIFACT, FAIL, INCONCLUSIVE,  # noqa: E402
                                   MUST_BE_DECIDED, PASS, UNRESOLVED,
                                   VERIFIED, load_run, reconstruct)
from src.eval.verification_gates import overall, run_all      # noqa: E402

LOGS = PROJECT_ROOT / "result_logs"
OUT = LOGS / "verification"
MARK = {PASS: "PASS", FAIL: "**FAIL**", INCONCLUSIVE: "*INCONCLUSIVE*"}


def figure(run: Dict, r, gates: List[Dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by = {g["gate"]: g for g in gates}
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.6))
    col = {PASS: "#009E73", FAIL: "#D55E00", INCONCLUSIVE: "#999999"}

    # 1 null distribution
    ax = axes[0][0]
    n1 = by.get(1, {}).get("numbers", {})
    if "null_mean" in n1:
        ax.axvline(n1["observed"], color="#D55E00", lw=2, label="observed")
        ax.axvline(n1["null_mean"], color="#0072B2", lw=2, label="null mean")
        ax.axvline(n1["null_p95"], color="crimson", ls=":", lw=1.6,
                   label="null p95")
        ax.axvline(1.0 / r.n_classes, color="grey", ls="--", lw=1.2,
                   label="chance")
        ax.set_xlabel("accuracy")
        ax.legend(fontsize=7)
    ax.set_title("1 shuffle control", loc="left", fontsize=10)

    # 2 seed stability
    ax = axes[0][1]
    n2 = by.get(2, {}).get("numbers", {})
    if n2.get("accuracies"):
        a = n2["accuracies"]
        ax.plot(range(len(a)), a, "o-", color="#0072B2")
        ax.axhline(a[0], ls=":", color="grey")
        ax.set_xticks(range(len(a)))
        ax.set_xticklabels([str(s) for s in n2.get("seeds", [])], fontsize=7,
                           rotation=30)
        ax.set_ylabel("accuracy")
    ax.set_title("2 split stability", loc="left", fontsize=10)

    # 3 replication
    ax = axes[0][2]
    n3 = by.get(3, {}).get("numbers", {})
    if n3.get("other_corpora_lift"):
        ks = [r.corpus] + list(n3["other_corpora_lift"])
        vs = [n3.get("this_corpus_lift", 0)] + list(
            n3["other_corpora_lift"].values())
        ax.bar(range(len(ks)), vs,
               color=["#0072B2"] + ["#999999"] * (len(ks) - 1),
               edgecolor="black", linewidth=0.6)
        ax.axhline(0, color="grey", lw=1)
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels(ks, fontsize=7, rotation=20)
        ax.set_ylabel("lift over chance")
    ax.set_title("3 external replication", loc="left", fontsize=10)

    # 4 band profile
    ax = axes[0][3]
    n4 = by.get(4, {}).get("numbers", {})
    if n4.get("per_band"):
        ks = list(n4["per_band"])
        ax.plot(range(len(ks)), [n4["per_band"][k] for k in ks], "o-",
                color="#0072B2")
        ax.axhline(n4.get("threshold", np.nan), ls=":", color="crimson")
        ax.axhline(1.0 / r.n_classes, ls="--", color="grey")
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels(ks, fontsize=7, rotation=35)
        ax.set_ylabel("accuracy")
    ax.set_title("4 band profile", loc="left", fontsize=10)

    # 5 adversarial controls
    ax = axes[1][0]
    n5 = by.get(5, {}).get("numbers", {})
    if n5.get("controls"):
        ks = list(n5["controls"])
        ax.barh(range(len(ks)), [n5["controls"][k] for k in ks],
                color="#999999", edgecolor="black", linewidth=0.6)
        ax.axvline(n5.get("threshold", np.nan), ls=":", color="crimson")
        ax.set_yticks(range(len(ks)))
        ax.set_yticklabels(ks, fontsize=7)
    ax.set_title("5 controls that should fail", loc="left", fontsize=10)

    # 6 degradation
    ax = axes[1][1]
    n6 = by.get(6, {}).get("numbers", {})
    if n6.get("channel_curve"):
        fr = n6["fractions"]
        ax.plot(fr, [n6["channel_curve"][str(f)] if str(f) in n6["channel_curve"]
                     else n6["channel_curve"][f] for f in fr], "o-",
                color="#0072B2", label="channels")
        ax.plot(fr, [n6["trial_curve"][str(f)] if str(f) in n6["trial_curve"]
                     else n6["trial_curve"][f] for f in fr], "s-",
                color="#D55E00", label="trials")
        ax.axhline(1.0 / r.n_classes, ls="--", color="grey")
        ax.set_xlabel("fraction retained")
        ax.legend(fontsize=7)
    ax.set_title("6 graceful degradation", loc="left", fontsize=10)

    # 7 ordering
    ax = axes[1][2]
    n7 = by.get(7, {}).get("numbers", {})
    if "within_subject" in n7:
        ax.bar([0, 1], [n7["within_subject"], n7["loso"]],
               color=["#0072B2", "#D55E00"], edgecolor="black", linewidth=0.6)
        ax.axhline(n7.get("threshold", np.nan), ls=":", color="crimson")
        ax.axhline(n7.get("chance", np.nan), ls="--", color="grey")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["within", "LOSO"],
                                                  fontsize=8)
    ax.set_title("7 ordering sanity", loc="left", fontsize=10)

    # summary
    ax = axes[1][3]
    ax.axis("off")
    for i, g in enumerate(sorted(gates, key=lambda x: x["gate"])):
        ax.text(0.02, 0.92 - i * 0.115,
                f"{g['gate']}  {g['name'][:26]}", fontsize=8.5,
                transform=ax.transAxes)
        ax.text(0.98, 0.92 - i * 0.115, g["verdict"], fontsize=8.5,
                ha="right", transform=ax.transAxes,
                color=col.get(g["verdict"], "black"), weight="bold")
    ax.set_title("verdicts", loc="left", fontsize=10)

    fig.suptitle(f"S2B verification -- {run['run_id']}\n"
                 f"{run.get('task')} | {run.get('protocol')} | "
                 f"accuracy {run.get('accuracy'):.4f} vs chance "
                 f"{1.0 / r.n_classes:.3f}", fontsize=11.5, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"wrote {path}")


def report(run: Dict, r, gates: List[Dict], verdict: str,
           wall: float) -> str:
    A: List[str] = []
    w = A.append
    ch = 1.0 / r.n_classes
    w(f"# Verification -- `{run['run_id']}`")
    w("")
    w(f"**OVERALL: {verdict}**")
    w("")
    w(f"`{run.get('task')}` | {run.get('protocol')} | {run.get('model')} | "
      f"accuracy **{run['accuracy']:.4f}** against a chance of {ch:.3f} and a "
      f"per-subject threshold of {r.threshold():.3f}")
    w("")

    fails = [g for g in gates if g["verdict"] == FAIL]
    if fails:
        w("## Failures, first and unsoftened")
        w("")
        for g in fails:
            w(f"- **Gate {g['gate']} ({g['name']}) FAILED** -- {g['detail']}"
              + ("  *(the gate raised; an exception is a FAIL, never a PASS)*"
                 if g.get("raised") else ""))
        w("")

    w("## The seven gates")
    w("")
    w("| # | gate | verdict | what it found |")
    w("|---|---|---|---|")
    for g in sorted(gates, key=lambda x: x["gate"]):
        w(f"| {g['gate']} | {g['name']} | {MARK[g['verdict']]} | "
          f"{g['detail']} |")
    w("")

    w("## Before and after")
    w("")
    w("| | accuracy |")
    w("|---|---|")
    w(f"| as logged | {r.logged_accuracy:.4f} |")
    w(f"| reconstructed from provenance | {r.reproduced_accuracy:.4f} |")
    n1 = next((g["numbers"] for g in gates if g["gate"] == 1), {})
    if "null_mean" in n1:
        w(f"| its own shuffled null (mean) | {n1['null_mean']:.4f} |")
        w(f"| null 95th percentile | {n1['null_p95']:.4f} |")
    n7 = next((g["numbers"] for g in gates if g["gate"] == 7), {})
    if "loso" in n7:
        w(f"| same pipeline, cross-subject | {n7['loso']:.4f} |")
    w("")
    w("The reconstruction is asserted equal to the logged value before any "
      "gate runs. A gate battery applied to a pipeline that does not "
      "reproduce the run would be auditing a different experiment.")
    w("")

    w("## What to report")
    w("")
    if verdict == VERIFIED:
        w("**This result survived all seven gates and should be treated as a "
          "headline finding.** It may be quoted with its threshold, group "
          "test and CI, and the verification record cited alongside it. State "
          "the scope it was verified at -- this corpus, this protocol, this "
          "feature set -- and no wider.")
    elif verdict == ARTIFACT:
        w("**Do not report this as a positive result.** At least one gate "
          "failed, and the failure names a mechanism rather than a doubt. The "
          "number may still be reported as what it is -- the output of a "
          "pipeline with a named confound -- but not as evidence of decoding.")
        for g in fails:
            w(f"  - gate {g['gate']}: {g['detail']}")
    else:
        w("**Not resolved either way.** No gate failed, but at least one of "
          f"the gates that can actually catch a leak ({', '.join(map(str, MUST_BE_DECIDED))}) "
          "could not be decided on this corpus. Report the result with the "
          "unresolved gate named, and do not describe it as verified.")
        for g in gates:
            if g["gate"] in MUST_BE_DECIDED and g["verdict"] != PASS:
                w(f"  - gate {g['gate']} ({g['name']}): {g['verdict']} -- "
                  f"{g['detail']}")
    w("")
    w("## Provenance")
    w("")
    w(f"Audited run `{run['run_id']}`, cache `{run.get('cache')}`, git "
      f"`{str(run.get('git_sha'))[:12]}`, seed {r.seed}. Verification took "
      f"{wall:.0f} s and did not modify the audited run.")
    return "\n".join(A) + "\n"


def main(a) -> int:
    import os
    os.environ.setdefault("OMP_NUM_THREADS", str(a.omp))
    t0 = time.time()

    run = load_run(a.run_id, LOGS)
    print(f"auditing {a.run_id}\n  {run.get('task')} | {run.get('protocol')} "
          f"| accuracy {run.get('accuracy'):.4f}", flush=True)
    r = reconstruct(run)
    print(f"  reconstruction reproduces the run "
          f"({r.reproduced_accuracy:.6f}) OK", flush=True)

    only = ([int(x) for x in a.gates.split(",")]
            if a.gates and a.gates != "all" else None)
    gates: List[Dict] = []
    for g in run_all(r, LOGS, n_perm=a.n_perm, only=only):
        gates.append(g)
        print(f"  gate {g['gate']} {g['name']:<38}{g['verdict']}", flush=True)

    verdict = overall(gates)
    print(f"\nOVERALL: {verdict}  ({time.time() - t0:.0f} s)", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.run_id}.md").write_text(
        report(run, r, gates, verdict, time.time() - t0), encoding="utf-8")
    (OUT / f"{a.run_id}.json").write_text(json.dumps(
        {"run_id": a.run_id, "overall": verdict,
         "logged_accuracy": r.logged_accuracy,
         "reproduced_accuracy": r.reproduced_accuracy,
         "chance": 1.0 / r.n_classes, "threshold": r.threshold(),
         "n_perm": a.n_perm, "gates": gates,
         "wall_clock_s": round(time.time() - t0, 1)},
        indent=1), encoding="utf-8")
    print(f"wrote {OUT / (a.run_id + '.md')}")
    figure(run, r, gates,
           PROJECT_ROOT / "figures" / f"verification_{a.run_id}.png")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_id", required=True)
    ap.add_argument("--gates", default="all",
                    help="'all' or a comma-separated subset, e.g. 1,2,5,7. A "
                         "gate not requested is reported INCONCLUSIVE, never "
                         "silently dropped.")
    ap.add_argument("--n_perm", type=int, default=200)
    ap.add_argument("--omp", type=int, default=4)
    raise SystemExit(main(ap.parse_args()))
