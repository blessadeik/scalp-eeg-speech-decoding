"""
Markdown report generators must pass encoding="utf-8" explicitly.

`Path.write_text` defaults to the LOCALE codepage, which is cp1252 on Windows
and cannot encode the characters these reports actually contain:

    restat_existing.py      α   ("alpha = 0.05" threshold captions)
    make_r1b_report.py      ≥   ("trainable means train accuracy ≥ 0.45")
    make_r1_report.py       →   ("(N, C, T) -> (N, 6C, T)" descriptions)

Each died with UnicodeEncodeError on the first Windows run — restat mid-way
through summary_v2.md, leaving a .md.tmp behind; the two R1 generators before
writing anything, which blocked a session deliverable. macOS defaults to UTF-8,
so none of it surfaced across 240 logged runs on the original machine.

This is a STATIC check on purpose: running the generators for real would
overwrite committed reports, and the defect is visible in the call itself.

SCOPE: every text write in scripts/ and src/, not a hand-maintained list. An
audit on 2026-08-18 found 31 sites across 25 files; all were swept the same day.
A whole-tree check is what keeps the next new script from reintroducing it —
a named list only guards what someone remembered to add. `_archive/` is excluded
because nothing there is to be run.

Sites that write JSON are included deliberately even though `json.dumps`
defaults to ensure_ascii=True and is safe today: that safety is one
`ensure_ascii=False` away from vanishing, and being explicit costs nothing.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Every runnable module, not a hand-maintained list — see the module docstring.
GUARDED = sorted(
    str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
    for root in ("scripts", "src")
    for p in (PROJECT_ROOT / root).rglob("*.py")
    if "_archive" not in p.parts)

# The generators whose failures motivated this guard. Kept as an explicit
# tripwire so a glob that silently stops matching cannot make the suite vacuous.
MUST_BE_COVERED = [
    "scripts/restat_existing.py",
    "scripts/make_r1b_report.py",
    "scripts/make_r1_report.py",
    "src/utils/result_logger.py",   # appends summary_v2.csv on EVERY logged run
]


def _write_calls(path: Path) -> list[tuple[int, str, bool]]:
    """(lineno, func_name, has_encoding_kwarg) for every text write call."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
        if name == "write_text":
            pass
        elif name == "open":
            mode = ""
            if len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
                mode = str(node.args[1].value)
            if ("w" not in mode and "a" not in mode) or "b" in mode:
                continue
        else:
            continue
        has_enc = any(kw.arg == "encoding" for kw in node.keywords)
        out.append((node.lineno, name, has_enc))
    return out


@pytest.mark.parametrize("rel", GUARDED)
def test_every_module_writes_text_utf8_explicitly(rel: str):
    path = PROJECT_ROOT / rel
    calls = _write_calls(path)
    missing = [(ln, nm) for ln, nm, enc in calls if not enc]
    assert not missing, (
        f"{rel} writes text without encoding='utf-8' at "
        f"{['%s:%d' % (nm, ln) for ln, nm in missing]}. Path.write_text and "
        f"open() default to the LOCALE codepage — cp1252 on Windows — which "
        f"raises UnicodeEncodeError on any non-ASCII content. Pass "
        f"encoding='utf-8' explicitly.")


def test_the_sweep_actually_covers_the_writers_that_broke():
    """
    GUARDED is a glob, so a refactor that moved these files would silently
    shrink coverage to nothing while every test above still passed.
    """
    assert len(GUARDED) >= 30, f"only {len(GUARDED)} modules discovered"
    for rel in MUST_BE_COVERED:
        assert rel in GUARDED, f"{rel} dropped out of the sweep"
        assert _write_calls(PROJECT_ROOT / rel), (
            f"{rel} no longer has a text write call — has the writer moved?")
