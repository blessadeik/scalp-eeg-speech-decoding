"""
Where inside a KaraOne segment a fixed-length window is taken.

WHY THIS EXISTS
---------------
`scripts/build_route_b_cache.py` takes the FIRST `win_sec` seconds of each
segment. For the speech class that is the first 4 s of a ~5 s `thinking`
segment; for the rest class it is the first 4 s of a ~5 s `clearing` segment.
Because clearing precedes the stimulus and thinking follows it, the two classes
sit at systematically different positions relative to the stimulus -- the S2 C4
confound.

Testing that confound means re-extracting the same segments at a DIFFERENT
offset, which means the offset has to be an explicit, assertable object rather
than an implicit `[start : start + win]`. Hence this module. Every window must
lie wholly inside its own segment: a window that overran the clearing offset
would contain part of the stimulus period, which is exactly what the control
is trying to hold constant.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

__all__ = ["WindowSpec", "WindowTooShort", "window_bounds"]


class WindowTooShort(ValueError):
    """The requested window does not fit inside the segment.

    Raised rather than clipped. A silently shortened window would change the
    number of samples the band-power features integrate over, so two cells
    would no longer be comparable while still looking as though they were.
    """


@dataclass(frozen=True)
class WindowSpec:
    """
    anchor : "onset"  -- window starts `pad` samples after the segment onset.
                         `WindowSpec("onset", 0)` reproduces the cached
                         extraction exactly.
             "offset" -- window ENDS `pad` samples before the segment offset.
                         For `clearing` the offset IS the stimulus onset, so
                         this is the rest window closest in time to the
                         stimulus that the segment allows.
    pad : samples, always measured inward from the named edge.
    """
    anchor: str
    pad: int = 0

    def __post_init__(self) -> None:
        if self.anchor not in ("onset", "offset"):
            raise ValueError(f"anchor must be 'onset' or 'offset', "
                             f"got {self.anchor!r}")
        if self.pad < 0:
            raise ValueError(f"pad must be >= 0, got {self.pad}")


def window_bounds(spec: WindowSpec, seg: Tuple[int, int], win: int,
                  allow_overrun: bool = False) -> Tuple[int, int]:
    """
    Half-open [lo, hi) sample bounds of `spec` within segment `seg`.

    `seg` is the (start, end) pair as stored in KaraOne's `epoch_inds.mat`,
    in samples at the recording rate; `win` is the window length in the same
    units. Raises WindowTooShort if the window would leave the segment.

    `allow_overrun` reproduces a defect in `scripts/build_route_b_cache.py`,
    which computes `end = start + win` and checks it against the RECORDING
    length only, never against the segment offset -- so a segment shorter than
    the window is silently extended into the next trial phase. Exactly one
    KaraOne segment is affected (MM09 clearing[34], 3.350 s against the 4 s
    window). The flag exists so the C4 anchor cell can reproduce the cached
    extraction bit-for-bit; it must never be set for a shifted cell, whose
    whole purpose is that the window stays inside its own phase.

    It is refused for the "offset" anchor, which exists to sit flush against
    the segment end -- overrunning there would push the window past that
    boundary and destroy the property the time-shift cells rely on.
    """
    s0, s1 = int(seg[0]), int(seg[1])
    if s1 <= s0:
        raise ValueError(f"empty segment {seg}")
    if allow_overrun and spec.anchor != "onset":
        raise ValueError(
            f"allow_overrun is only meaningful for the 'onset' anchor; "
            f"{spec.anchor!r} anchors on the segment end, which is the "
            f"boundary the overrun would cross")
    if spec.anchor == "onset":
        lo = s0 + spec.pad
        hi = lo + win
    else:
        hi = s1 - spec.pad
        lo = hi - win
    if lo < s0 or (hi > s1 and not allow_overrun):
        raise WindowTooShort(
            f"{spec} needs samples [{lo}, {hi}) but segment {seg} spans "
            f"[{s0}, {s1}) -- {s1 - s0} samples for a {win}-sample window")
    return lo, hi
