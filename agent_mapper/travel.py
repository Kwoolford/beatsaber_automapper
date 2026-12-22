"""TRAVEL — where the hands go between cuts: how fast each hand must move from one cut's exit to the next cut's entry, and
where the two hands' paths meet. Compared with the top maps of the same difficulty.

    session.py ID travel [BARS]

`hurry` = distance from exit to next entry (grid cells) divided by the time between the two cuts. `meet` = both hands cutting
within a 16th of each other with paths closer than half a cell. A plain reversal has a hurry near 0: the hand is already there.
"""

from __future__ import annotations

import numpy as np

import armpath as AP
import strokes as ST


def _near(a: dict, b: dict) -> float:
    """Shortest distance between two swing paths, sampled at the same share of each swing (both hands move at once)."""
    t = np.linspace(0, 1, 9)[:, None]
    p = np.array(a["entry"]) * (1 - t) + np.array(a["exit"]) * t
    q = np.array(b["entry"]) * (1 - t) + np.array(b["exit"]) * t
    return float(np.sqrt(((p - q) ** 2).sum(1)).min())


def rows(sw: list[dict], spb: float) -> tuple[list, list]:
    hurry, meet = [], []
    for c in (0, 1):
        h = [x for x in sw if x["c"] == c]
        for a, b in zip(h, h[1:]):
            dt = (b["b"] - a["b"]) * spb
            if .05 < dt < 1.2:
                hurry.append((float(np.hypot(*(np.array(b["entry"]) - np.array(a["exit"])))) / dt, c, b["b"], dt))
    L, R = ([x for x in sw if x["c"] == c] for c in (0, 1))
    j = 0
    for x in L:
        while j < len(R) and (R[j]["b"] - x["b"]) * spb < -.13:
            j += 1
        k = j
        while k < len(R) and (R[k]["b"] - x["b"]) * spb < .13:
            d = _near(x, R[k])
            meet.append((d, x["b"], (R[k]["b"] - x["b"]) * spb))
            k += 1
    return hurry, meet


def numbers(sw: list[dict], spb: float) -> dict[str, float]:
    h, m = rows(sw, spb)
    v = np.array([x[0] for x in h]) if h else np.array([np.nan])
    return {"hurry, middle swing (cells/s)": float(np.median(v)), "hurry, hardest 5 %": float(np.percentile(v, 95)),
            "hurry, hardest swing": float(v.max()), "hands meet, share of near-together cuts": float(np.mean([x[0] < .5 for x in m])) if m else np.nan}


def report(s, bars: str | None = None) -> str:
    sw = AP.swings(s.zip)
    if bars:
        lo, hi = s.bar_beats(*s.bar_range(bars))
        sw = [x for x in sw if lo - .02 <= x["b"] < hi - .02]
    spb = 60 / s.meta["bpm"]
    mine = numbers(sw, spb)
    H = [numbers(r["swings"], 60 / r["bpm"]) for r in ST.load(s.meta["difficulty"])]
    out = [f"{'':42s}{'you':>6} {'p10':>6} {'p50':>6} {'p90':>6}  (top maps, whole songs)"]
    for k, v in mine.items():
        p = np.nanpercentile([x[k] for x in H], [10, 50, 90])
        out.append(f"{k:42s}{v:6.2f} {p[0]:6.2f} {p[1]:6.2f} {p[2]:6.2f}" + ("  <- above" if v > p[2] else ""))
    h, m = rows(sw, spb)
    out.append("most hurried: " + ", ".join(f"{s.addr(b)} {'LR'[c]} {v:.0f} ({dt * 1000:.0f} ms)" for v, c, b, dt in sorted(h, reverse=True)[:12]))
    out.append("hands closest: " + ", ".join(f"{s.addr(b)} ({d:.1f})" for d, b, _ in sorted(m)[:14] if d < .5))
    return "\n".join(out)
