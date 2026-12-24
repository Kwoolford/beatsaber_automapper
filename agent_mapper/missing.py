"""Which figures do most top maps share that this map hardly uses? (M120)

A figure is two or three cuts in a row, by either arm, with the gap between them. Lanes and arrows are written as if each
arm were the right one, so a figure and its mirror count together: 10↙ is a cut that crosses the centre.

    session.py ID missing                # the whole map against the top maps of its difficulty
"""
from __future__ import annotations

import collections

import strokes as ST

FAR = .55        # seconds; two cuts further apart are not one figure
SHARE = {2: .6, 3: .35}


def _gap(q: float) -> str:
    return "with" if q < .02 else "16th" if q < .17 else "8th" if q < .33 else "beat"


def figures(sw: list[dict], spb: float, n: int) -> collections.Counter:
    s, out = sorted(sw, key=lambda x: (x["b"], x["c"])), collections.Counter()
    for i in range(len(s) - n + 1):
        w = s[i:i + n]
        g = [(b["b"] - a["b"]) * spb for a, b in zip(w, w[1:])]
        if max(g) <= FAR:
            out[tuple(("A" if x["c"] == w[0]["c"] else "B", *ST.key(x)) for x in w), tuple(map(_gap, g))] += 1
    return out


def missing(mine: list[dict], spb: float, corpus: list[tuple[list[dict], float]], n: int) -> list[tuple]:
    """(maps that use it, their median per 100 cuts, mine per 100, figure), biggest hole first."""
    human = [(figures(sw, q, n), len(sw)) for sw, q in corpus]
    me, used, out = figures(mine, spb, n), collections.Counter(), []
    for c, _ in human:
        used.update(c.keys())
    for k, m in used.items():
        if m >= SHARE[n] * len(human):
            v = sorted(100 * c[k] / z for c, z in human)[len(human) // 2]
            own = 100 * me[k] / len(mine)
            if own < v / 3:
                out.append((m, v, own, k))
    return sorted(out, key=lambda q: q[2] - q[1])


def text(fig) -> str:
    cuts, gaps = fig
    one = lambda c: f"{c[0]} {c[1]}{c[2]}{c[3]}"  # noqa: E731
    return one(cuts[0]) + "".join(f", {g if g == 'with' else ('an ' if g[0] == '8' else 'a ') + g + ' later'} {one(c)}" for g, c in zip(gaps, cuts[1:]))


def report(s) -> str:
    d = s.meta["difficulty"]
    corpus = [(r["swings"], 60 / r["bpm"]) for r in ST.load(d)]
    out = [f"# {s.id}: figures most of {len(corpus)} top {d} maps use and this one hardly does. A and B are the two arms, either way round; both are written as",
           "# if they were the right arm (10↙ crosses the centre). The gap is by time (a 16th at 120 BPM). A list of ideas, not a quota: use one where the music asks."]
    for n in (2, 3):
        for m, v, own, k in missing(s.swings(), s.spb, corpus, n)[:12]:
            out.append(f"{m:3d} maps, {v:.2f} per 100 cuts against {own:.2f}: {text(k)}")
    return "\n".join(out) if len(out) > 2 else out[0] + "\nnothing"
