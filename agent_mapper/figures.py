"""FIGURES — does the map remember itself, does it breathe, and does it save its doubles? Compared with the top maps of the same difficulty.

    session.py ID figures [BARS]

A figure = n successive swings of one hand with the same cells, cuts and rhythm; a mirror image in the other hand counts.
The table says what share of them had been played within the last 32 beats. Then: which bars replay which, and the long rests.
Read it, do not aim for it: a riff that returns should be recognisable, and a copy that never breaks reads as pasted.
"""

from __future__ import annotations

import numpy as np

import armpath as AP
import strokes as ST


def figures(sw: list[dict], n: int) -> tuple[float, list[tuple[float, float]]]:
    """Share of n-swing figures already played within 32 beats, and (beat, beat it was last played) for each that was."""
    ev = []
    for c in (0, 1):
        h = [x for x in sw if x["c"] == c]
        for i in range(len(h) - n + 1):
            g = h[i:i + n]
            if g[-1]["b"] - g[0]["b"] <= 8:
                ev.append((g[0]["b"], tuple(ST.key(x) for x in g), tuple(round((x["b"] - g[0]["b"]) * 4) for x in g)))
    ev.sort(key=lambda e: e[0])
    seen, back = {}, []
    for b, k, t in ev:
        if (k, t) in seen and n / 8 < b - seen[k, t] <= 32:
            back.append((b, seen[k, t]))
        seen[k, t] = b
    return len(back) / max(len(ev), 1), back


def rests(sw: list[dict], spb: float, longer: float) -> list[tuple[float, float]]:
    t = sorted(x["b"] for x in sw)
    return [(a, (b - a) * spb) for a, b in zip(t, t[1:]) if (b - a) * spb > longer]


def one_voice(sw: list[dict], spb: float, longer: float = 5.0) -> list[tuple[float, float]]:
    """(start beat, seconds) of the stretches in which the hands never cut together."""
    ev: dict[int, list] = {}
    for x in sw:
        ev.setdefault(round(x["b"] * 16), []).append((x["b"], x["c"]))
    k = sorted(ev)
    both = [i for i in k if len({c for _, c in ev[i]}) == 2]
    edges = [ev[i][0][0] for i in (k[0], *both, k[-1])]
    return [(a, (b - a) * spb) for a, b in zip(edges, edges[1:]) if (b - a) * spb > longer]


def numbers(sw: list[dict], spb: float) -> dict[str, float]:
    t = [x["b"] for x in sw]
    minutes = max((max(t) - min(t)) * spb / 60, 1e-6)
    out = {f"figure of {n} came back": figures(sw, n)[0] for n in (3, 4, 6, 8)}
    v = [d for _, d in one_voice(sw, spb, 0)]
    out |= {"longest without a double, s": max(v), "song in such stretches > 5 s": sum(d for d in v if d > 5) / (minutes * 60)}
    return out | {f"rests over {s} s, a minute": len(rests(sw, spb, s)) / minutes for s in (.45, .7, .95, 1.4)}


def report(s, bars: str | None = None) -> str:
    sw = AP.swings(s.zip)
    if bars:
        lo, hi = s.bar_beats(*s.bar_range(bars))
        sw = [x for x in sw if lo - .02 <= x["b"] < hi - .02]
    if len(sw) < 2:
        return "fewer than two swings here"
    spb = 60 / s.meta["bpm"]
    H = [numbers(r["swings"], 60 / r["bpm"]) for r in ST.load(s.meta["difficulty"]) if len(r["swings"]) > 80]
    out = [f"{'':30s}{'you':>6} {'p10':>6} {'p50':>6} {'p90':>6}  (top maps, whole songs)"]
    for k, v in numbers(sw, spb).items():
        p = np.percentile([x[k] for x in H], [10, 50, 90])
        out.append(f"{k:30s}{v:6.2f} {p[0]:6.2f} {p[1]:6.2f} {p[2]:6.2f}" + ("  <- outside" if v < p[0] or v > p[2] else ""))
    pairs: dict[tuple[str, str], int] = {}
    for b, a in figures(sw, 4)[1]:
        k = (s.addr(b).split(".")[0], s.addr(a).split(".")[0])
        pairs[k] = pairs.get(k, 0) + 1
    out.append("bars that replay a bar (figures of 4): " + (", ".join(f"{b}<-{a} x{n}" for (b, a), n in pairs.items() if n > 1) or "none"))
    out.append("no doubles for over 5 s, from: " + (", ".join(f"{s.addr(b)} ({d:.0f} s)" for b, d in one_voice(sw, spb)) or "none: doubles everywhere mean nothing anywhere"))
    out.append("longest rests, after: " + (", ".join(f"{s.addr(b)} ({d:.1f} s)" for b, d in sorted(sorted(rests(sw, spb, .45), key=lambda r: -r[1])[:12])) or "none"))
    return "\n".join(out)
