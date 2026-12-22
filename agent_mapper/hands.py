"""HANDS — which hand plays which sound, and does every handover have a reason?

    session.py ID hands [BARS]

One line per hand and phrase: `R 7.1.0-7.4.2 (8) e.gtr x8`. A phrase ends where the hand rests for a second or more.
"passed back and forth": single notes of ONE sound going L-R-L-R (4 or more) although one hand could play them, with no beat where both meet.
That needs a reason (M2): another instrument, a new phrase, a shared hit, a run too fast for one hand, or a level where one hand can't play 8ths (Normal, Easy).
The split per 4 bars is only there to show that uneven is normal. Never even it out.
"""

from __future__ import annotations

import collections

import numpy as np

import armpath as AP
import intent as IN
import strokes as ST

SLOWEST, FASTEST = 1.0, .15        # seconds between two notes of a line: longer is a new phrase, shorter needs both hands


def bounces(ev: list[tuple[float, set, str]], spb: float, least: int = 4, same: bool = True) -> list[list[int]]:
    """Runs of single notes that change hands every time. ev = (beat, hands, sound) in order."""
    out, run = [], []
    for i, (b, h, snd) in enumerate(ev):
        ok = False
        if run and len(h) == 1:
            pb, ph, ps = ev[run[-1]]
            ok = h != ph and FASTEST <= (b - pb) * spb <= SLOWEST and (not same or snd == ps)
        if ok:
            run.append(i)
        else:
            if len(run) >= least:
                out.append(run)
            run = [i] if len(h) == 1 else []
    return out + ([run] if len(run) >= least else [])


def moments(sw: list[dict], sound=lambda x: "") -> list[tuple[float, set, str]]:
    d: dict[int, list] = {}
    for x in sw:
        e = d.setdefault(round(x["b"] * 16), [x["b"], set(), ""])
        e[1].add(x["c"])
        e[2] = e[2] or sound(x)
    return [tuple(d[k]) for k in sorted(d)]


def share(sw: list[dict], spb: float) -> float:
    """Share of the swings inside L-R-L-R runs of 5 or more, whatever they play (human maps don't name sounds)."""
    return sum(map(len, bounces(moments(sw), spb, 5, False))) / max(len(sw), 1)


def report(s, bars: str | None = None) -> str:
    spb, sw = 60 / s.meta["bpm"], AP.swings(s.zip)
    named = {}
    for n in s.map().dat["colorNotes"]:
        named.setdefault((round(n["b"] * 16), n["c"]), IN.sound(n) or "?")
    if bars:
        lo, hi = s.bar_beats(*s.bar_range(bars))
        part = [x for x in sw if lo - .02 <= x["b"] < hi - .02]
    else:
        part = sw
    snd = lambda x: named.get((round(x["b"] * 16), x["c"]), "?")
    out = []
    if bars:
        ph = []
        for c in (0, 1):
            run = []
            for x in [x for x in part if x["c"] == c] + [None]:
                if run and (x is None or (x["b"] - run[-1]["b"]) * spb >= SLOWEST):
                    n = collections.Counter(map(snd, run)).most_common(3)
                    ph.append((run[0]["b"], f"{'LR'[c]} {s.addr(run[0]['b'])}-{s.addr(run[-1]['b'])} ({len(run)})  " + ", ".join(f"{k} x{v}" for k, v in n)))
                    run = []
                if x:
                    run.append(x)
        out += [t for _, t in sorted(ph)]
    ev = moments(part, snd)
    b = bounces(ev, spb)
    out.append("one sound passed back and forth: " + ("; ".join(f"{s.addr(ev[r[0]][0])}-{s.addr(ev[r[-1]][0])} {ev[r[0]][2]} x{len(r)}" for r in b) or "none"))
    H = np.percentile([share(r["swings"], 60 / r["bpm"]) for r in ST.load(s.meta["difficulty"]) if len(r["swings"]) > 80], [10, 50, 90])
    out.append(f"notes in L-R-L-R runs, any sound: {share(part, spb):.2f}   top maps {H[0]:.2f} / {H[1]:.2f} / {H[2]:.2f} (whole songs)")
    a, z = (s.bar_range(bars) if bars else (1, int(s.addr(max(x["b"] for x in sw)).split(".")[0])))
    split = []
    for i in range(a, z + 1, 4):
        lo, hi = s.bar_beats(i, min(i + 3, z))
        c = [x["c"] for x in part if lo - .02 <= x["b"] < hi - .02]
        split.append(f"{i}: {c.count(0)}/{c.count(1)}")
    out.append("L/R swings per 4 bars (uneven is fine): " + "  ".join(split))
    return "\n".join(out)
