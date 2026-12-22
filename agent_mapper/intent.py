#!/usr/bin/env python
"""INTENT — what every note plays, and which prominent sounds nobody plays.

A note names its sound when it is placed: `note 8.1.0 R 2,2 ↓ e.gtr`. `session.py <id> intent 1-8` then shows, per bar:
    who plays what         each instrument's notes by hand, so a missing lead hand is visible
    no sound named         notes without a reason
    not heard              the named instrument has no attack within 60 ms (wrong name, wrong time, or a missed attack)
    unanswered             attacks of the leading instrument, and strong drum hits, that have no note, with addresses

It asks questions; it does not grade. Leaving a sound out is a choice, but it should be one that was made.
Sounds: drums as kick snare hat crash, stems by their row name (e.gtr keys piano vocals bass ...), or `free` for a
note that only sets up the next swing.
"""
from __future__ import annotations

import songscore as SS

DRUMS = ("kick", "snare", "hat", "crash")
NAMES = {v: k for k, v in SS.SHORT.items()}
NEAR = 0.060


def parse(word: str) -> str:
    w = word.lower()
    if w in DRUMS or w in NAMES or w == "free":
        return w
    if w in SS.SHORT:
        return SS.SHORT[w]
    raise ValueError(f"unknown sound {word!r}: {' '.join(DRUMS)} {' '.join(NAMES)} free")


def sound(n: dict) -> str | None:
    return (n.get("customData") or {}).get("snd")


def attacks(sc: dict, snd: str, t0: float, t1: float) -> list[float]:
    if snd in DRUMS:
        return [h[0] for h in SS._in_bar(sc["stems"]["drums"]["hits"], t0, t1) if h[1] == snd]
    st = sc["stems"][NAMES[snd]]
    x = sorted(q[0] for q in SS._in_bar(st.get("notes") or st.get("hits") or [], t0, t1) + SS._in_bar(st.get("lead", []), t0, t1))
    return [q for i, q in enumerate(x) if i == 0 or q - x[i - 1] > 0.045]


def leads(sc: dict, bar: int) -> list[str]:
    """The melody stems within 6 dB of the bar's leading one (as heard)."""
    lv = sorted(((v[bar - 1], k) for k, v in sc["heard"].items() if k not in ("drums", "bass", "sfx")), reverse=True)
    return [SS.SHORT[k] for v, k in lv if v > lv[0][0] - 6 and v > -45][:2]


def text(s, bars: str) -> str:
    b0, b1 = s.bar_range(bars)
    sc, notes = s.score, s.map().notes
    grid = sc["grid"]
    out = []
    for bar in range(b0, b1 + 1):
        t0 = SS.bar_start(sc, bar)
        t1 = t0 + grid["bar_s"]
        lo, hi = s.bar_beats(bar, bar)
        ns = [n for n in notes if lo - 1e-3 <= n["b"] < hi - 1e-3]
        # note times on the song's grid, so a session with an old phase still lines up
        at = {id(n): t0 + (n["b"] - lo) * s.spb for n in ns}
        out.append(f"── bar {bar} · {SS.spotlight(sc, bar)}")
        who: dict[str, list] = {}
        for n in ns:
            who.setdefault(sound(n) or "?", [0, 0])[n["c"]] += 1
        out.append("   plays: " + (", ".join(f"{k} L{v[0]} R{v[1]}" for k, v in who.items()) or "nothing"))
        none = [s.addr(n["b"]) for n in ns if not sound(n)]
        if none:
            out.append(f"   no sound named: {' '.join(none)}")
        lost = [f"{s.addr(n['b'])}({sound(n)})" for n in ns if sound(n) not in (None, "free")
                and not any(abs(x - 0.0 - at[id(n)]) < NEAR for x in attacks(sc, sound(n), t0 - .06, t1 + .06))]
        if lost:
            out.append(f"   not heard: {' '.join(lost)}")
        for snd in leads(sc, bar) + ["snare", "crash"]:
            x = attacks(sc, snd, t0, t1)
            if snd in ("snare", "crash"):
                x = [h[0] for h in SS._in_bar(sc["stems"]["drums"]["hits"], t0, t1) if h[1] == snd and h[2] >= 0.5]
            miss = [q for q in x if not any(abs(q - v) < NEAR for v in at.values())]
            if miss:
                cells = sorted({min(max(round((q - t0) / grid["spb"] * 4), 0), 15) for q in miss})
                out.append(f"   unanswered {snd}: {len(miss)} of {len(x)} at " + " ".join(f"{bar}.{c // 4 + 1}.{c % 4}" for c in cells))
    return "\n".join(out)
