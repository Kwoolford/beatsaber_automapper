#!/usr/bin/env python
"""CHECK: everything worth a second look, on one page, every line with its addresses.

    session.py <id> check [33-36]

Run it after each phrase you type. It lists, it never vetoes: a line here is a question ("did you mean this?"), and an
empty page is NOT a review. It cannot hear whether the notes play the song; for that read `view` bar by bar, then
`intent`, then `pace`. The first map checked clean on every line and its player gave it 1.5 out of 10.
"""
from __future__ import annotations

import hands as HD
import session as SE
import strokes as ST

GROUP = {0: "back", 1: "ring", 2: "left", 3: "right", 4: "center"}
# low crossings per 100 cuts in whole top maps, 25 / 50 / 75 % (tools/tangle.py)
CROSSED = {"ExpertPlus": (1.3, 1.8, 2.9), "Expert": (.4, 1.1, 2.2), "Hard": (0., .2, .9)}
ROLL = 50.0          # degrees the wrist turns between two cuts
# seconds one hand rests while the other keeps cutting; the median top map has 1-2 waits this long a minute, or fewer
IDLE = {"ExpertPlus": 1.25, "Expert": 1.5, "Hard": 1.5, "Normal": 2.0, "Easy": 2.0}


# top maps, every 8-bar passage, p10 / p50 / p90 (2026-12-23: 510 passages of Expert+ down to 126 of Easy)
CROSS = {"ExpertPlus": (.10, .23, .36), "Expert": (.07, .18, .32), "Hard": (0, .13, .27), "Normal": (0, .09, .26), "Easy": (0, .06, .20)}
WRIST = {"ExpertPlus": (.03, .09, .17), "Expert": (.05, .12, .20), "Hard": (.08, .18, .30), "Normal": (.10, .20, .40), "Easy": (.11, .23, .43)}
TRUE = {"ExpertPlus": (.39, .53, .65), "Expert": (.40, .48, .59), "Hard": (.37, .45, .57), "Normal": (.25, .48, .70), "Easy": (.21, .35, .52)}
SAME = {"ExpertPlus": (.38, .52, .65), "Expert": (.46, .61, .85), "Hard": (.57, .66, .75), "Normal": (.53, .86, 1.0), "Easy": (.44, .73, 1.0)}
INNER = {"ExpertPlus": (.22, .31, .56), "Expert": (.35, .48, .63), "Hard": (.33, .58, .72), "Normal": (.45, .60, .76), "Easy": (.53, .72, .91)}
SNARE = {"ExpertPlus": (0, .06, .22), "Expert": (.02, .11, .34), "Hard": (.04, .13, .36), "Normal": (.09, .15, .39), "Easy": (.17, .33, .51)}
PAIRED = {"ExpertPlus": (.19, .35, .57), "Expert": (.13, .26, .46), "Hard": (.06, .27, .44), "Normal": (.13, .28, .42), "Easy": (.10, .29, .33)}
CUTS = {"ExpertPlus": (16, 23, 33), "Expert": (14, 19, 26), "Hard": (10, 15, 21), "Normal": (8, 12, 17), "Easy": (6, 9, 14)}


def dark_flashes(m) -> dict[float, list[str]]:
    """Light flashes and fades with no note within a 16th: usually a light left behind when its note moved."""
    at = {round(n["b"] * 16) for n in m.notes}
    out: dict[float, list[str]] = {}
    for e in m.dat.get("basicBeatmapEvents", []):
        if e["et"] in GROUP and e["i"] in (2, 3, 6, 7, 10, 11) and not any(round(e["b"] * 16) + k in at for k in range(-4, 5)):
            out.setdefault(e["b"], []).append(GROUP[e["et"]])
    return out


def bare_snares(notes: list[dict], off: float, sc: dict, b0: int = 1, b1: int = 10**6) -> tuple[int, list[int]]:
    """(loud snares on 2 and 4, the 16ths of those nobody cuts), counting only bars the map plays in."""
    g, q = sc["grid"], [round((n["b"] - off) * 4) for n in notes]
    cut, per = set(q), {}
    for x in q:
        per[x // 16] = per.get(x // 16, 0) + 1
    sn = {round((h[0] - g["phase"]) / g["spb"] * 4) for h in sc["stems"].get("drums", {}).get("hits", []) if h[1] == "snare" and h[2] > .6}
    sn = sorted(x for x in sn if x % 16 in (4, 12) and per.get(x // 16, 0) >= 4 and b0 <= x // 16 + 1 <= b1)
    return len(sn), [x for x in sn if x not in cut]


def idle(sw: list[dict], spb: float, wait: float = 2.0) -> list[tuple[float, float, int]]:
    """(from, to, hand) where a hand waits `wait` seconds or more while the other cuts at least four times."""
    out = []
    for c in (0, 1):
        t = [x["b"] for x in sw if x["c"] == c]
        o = [x["b"] for x in sw if x["c"] != c]
        out += [(a, b, c) for a, b in zip(t, t[1:]) if (b - a) * spb >= wait and sum(a < x < b for x in o) >= 4]
    return sorted(out)


def rolls(sw: list[dict], least: float = ROLL) -> list[dict]:
    """The swings the wrist has to twist into, worst first."""
    return sorted((x for x in sw if x["rot"] >= least), key=lambda x: (-x["rot"], x["b"]))


def pecks(sw: list[dict], spb: float, fast: float = .16) -> list[tuple[float, int]]:
    """(beat, hand) of a quick cut straight back in the cell that hand has just cut: the second block hides behind the first."""
    out = []
    for c in (0, 1):
        h = sorted((x for x in sw if x["c"] == c), key=lambda x: x["b"])
        out += [(b["b"], c) for a, b in zip(h, h[1:]) if (b["b"] - a["b"]) * spb < fast and a["cells"][0] == b["cells"][0]]
    return sorted(out)


VEC = {0: (0, 1), 1: (0, -1), 2: (-1, 0), 3: (1, 0), 4: (-1, 1), 5: (1, 1), 6: (-1, -1), 7: (1, -1)}


def through(notes: list[dict]) -> list[tuple[float, str]]:
    """Both hands cut at the same instant and one saber has to start its swing in the cell of the other hand's block (M124)."""
    at: dict[float, list[dict]] = {}
    for n in notes:
        at.setdefault(round(n["b"], 2), []).append(n)
    out = []
    for b, ns in at.items():
        for n in ns:
            v = VEC.get(int(n["d"]))
            start = (n["x"] - v[0], n["y"] - v[1]) if v else None
            if any(o["c"] != n["c"] and (o["x"], o["y"]) == start and int(o["d"]) != int(n["d"]) for o in ns):
                out.append((b, "LR"[n["c"]]))
    return sorted(set(out))


def walled(notes: list[dict], walls: list[dict], spb: float, near: float = .07) -> list[tuple[float, str]]:
    """A cut in a wall's lane while the wall passes, in its rows or the row beside them: it looks, and swings, into the wall (M124)."""
    out = []
    for n in notes:
        for w in walls:
            x, y = int(w["x"]), int(w.get("y", 0))
            if (x <= n["x"] < x + max(int(w.get("w", 1)), 1) and y - 1 <= n["y"] <= y + int(w.get("h", 5))
                    and w["b"] - near / spb <= n["b"] <= w["b"] + w.get("d", 0) + near / spb):
                out.append((round(n["b"], 3), "LR"[n["c"]]))
    return sorted(set(out))


def report(s, bars: str | None = None) -> str:
    m, sw = s.map(), s.swings()
    lo, hi = s.bar_beats(*s.bar_range(bars)) if bars else (-1e9, 1e9)
    here = lambda b: lo - .02 <= b < hi - .02
    A, H = s.addr, "LR"
    rows: list[tuple[str, list[str]]] = []
    for k, v in SE._facts(m).items():
        rows.append((SE.FACT_LABEL[k], [f"{A(b)} {H[c]}" for b, c in sorted(v) if here(b)]))
    rows.append(("same direction twice within 0.3 s", [f"{A(b)} {H[c]}" for b, c, _ in SE.quick_resets(SE.swing_tags(s, m), s.spb) if here(b)]))
    rows.append(("sabers in each other's way", [f"{A(b)} {w}" for b, w in HD.clashes(sw, s.spb) if here(b)]))
    rows.append(("IMPOSSIBLE PAIR: one saber starts its swing inside the other hand's block (move one hand out a lane or change its cut)",
                 [f"{A(b)} {h}" for b, h in through(m.notes) if here(b)]))
    rows.append(("cut into or right beside a wall in its lane", [f"{A(b)} {h}" for b, h in walled(m.notes, m.dat["obstacles"], s.spb) if here(b)]))
    rows.append(("cut inside the same hand's arc", [f"{A(b)} {H[c]}" for b, c in HD.cut_while_holding(m.dat) if here(b)]))
    rows.append((f"wrist turns {ROLL:.0f}° or more, worst first (one is fine; one that sits in a riff comes back with it)", [f"{A(x['b'])} {H[x['c']]} {x['rot']:.0f}°" for x in rolls(sw) if here(x["b"])]))
    wait = IDLE[s.meta["difficulty"]]
    rows.append((f"one hand waits {wait:g} s or more (a rest you meant, or an arm stranded in a riff?)", [f"{H[c]} {A(a)} to {A(b)}" for a, b, c in idle(sw, s.spb, wait) if here(a) or here(b)]))
    rows.append(("flash with no note", [f"{A(b)} {'+'.join(v)}" for b, v in sorted(dark_flashes(m).items()) if here(b)]))
    rows.append(("HOOK: the note lies behind its own cut, so the hand goes past it and back (look at `motion`)",
                 [f"{A(x['b'])} {H[x['c']]}" for v, x in sorted(ST.along(sw, s.spb), key=lambda q: q[1]["b"]) if v < -.5 and here(x["b"])]))
    rows.append(("quick flick back in the same cell, the second block hides behind the first (2 % of top maps' quick reversals; go up a row or over a lane, M112)",
                 [f"{A(b)} {H[c]}" for b, c in pecks(sw, s.spb) if here(b)]))
    again = []
    for c in (0, 1):
        h = sorted((x for x in sw if x["c"] == c), key=lambda x: x["b"])
        again += [b for a, b in zip(h, h[1:]) if a["fore"] == b["fore"] and here(b["b"])]
    rows.append(("same way twice, the arm goes back up empty (the median top map never does; stiff when repeated)",
                 [f"{A(x['b'])} {H[x['c']]}" for x in sorted(again, key=lambda x: x["b"])]))
    b0, b1 = s.bar_range(bars) if bars else (1, 10**6)
    rows.append(("bars with exactly the same cuts", ["=".join(map(str, g)) for g in SE.same_bars(s, m) if any(b0 <= b <= b1 for b in g)]))
    silent = [n for n in m.notes if here(n["b"]) and not (n.get("customData") or {}).get("snd")]
    if not hasattr(s, "src"):                    # somebody else's map never names its sounds
        rows.append(("note that names no sound", [f"{A(n['b'])} {H[n['c']]}" for n in silent]))
    out = [f"# {s.id} {'bars ' + bars if bars else 'whole map'}: questions, not errors. Clean here says nothing about how good it is."]
    for name, v in rows:
        if v:
            out.append(f"{name} ({len(v)}): " + ", ".join(v[:14]) + (" …" if len(v) > 14 else ""))
    out.append("nothing on: " + (", ".join(name for name, v in rows if not v) or "-"))
    part = [x for x in sw if here(x["b"])]
    if len(part) >= 12:
        lo, mid, hi = CROSS[s.meta["difficulty"]]
        k = [(x["c"], ST.key(x)) for x in part]
        c = sum(q[0] <= 1 for _, q in k) / len(k)
        out.append(f"hands over the centre {c:.2f} (8-bar human passages {lo:.2f} / {mid:.2f} / {hi:.2f})"
                   + (" <- the arms stay at home: where could one cut travel across? (S6, M42)" if c < lo else ""))
        if not bars and s.meta["difficulty"] in CROSSED:
            x3 = CROSSED[s.meta["difficulty"]]
            x = 100 * len(HD.crossings(sw, s.spb)) / len(sw)
            out.append(f"staggered X, one arm cutting low across the other: {x:.1f} per 100 cuts (whole top maps " + " / ".join(f"{q:.1f}" for q in x3) + ")"
                       + (" <- every top Expert+ map does it: L 2,0 ↘ then R 1,0 ↙ half a beat later, then both open out (M119)" if x < x3[0] else ""))
        if bars and 6 <= b1 - b0 + 1 <= 10:
            lo, mid, hi = CUTS[s.meta["difficulty"]]
            out.append(f"different cuts {len(set(k))} (8-bar human passages {lo} / {mid} / {hi})" + (" <- few" if len(set(k)) < lo else ""))
        of = lambda t: " / ".join(f"{q:.2f}" for q in t[s.meta["difficulty"]])  # noqa: E731
        lanes = ST.low_alone(part)
        if len(lanes) >= 12:
            inner = lanes.count(1) / len(lanes)
            out.append(f"low cuts by one hand alone: outer {lanes.count(0) / len(lanes):.2f}, inner {inner:.2f}, across {lanes.count(2) / len(lanes):.2f} "
                       f"(inner in whole top maps {of(INNER)})"
                       + (" <- the hand keeps coming back beside the other one, so neither can cross (S19)" if inner > INNER[s.meta["difficulty"]][2] else ""))
        ups = [x["cells"][0][1] for x in part if 30 < x["dir"] % 360 < 150]          # dir: 90 = up
        if len(ups) >= 12 and s.meta["difficulty"] in ("Expert", "ExpertPlus"):
            top = ups.count(2) / len(ups)
            out.append(f"up cuts that start in the top row {top:.2f}, middle {ups.count(1) / len(ups):.2f}, bottom {ups.count(0) / len(ups):.2f} "
                       "(top row in whole top maps 0.27 / 0.48 / 0.73)" + (" <- every swing is the same full-height stroke (S1)" if top > .73 else ""))
        both = ST.doubles(part)
        if sum(both) >= 10:
            same = both[0] / sum(both)
            out.append(f"doubles with both arms up or both down {same:.2f}, one up one down {both[1] / sum(both):.2f} (same way in whole top maps {of(SAME)})"
                       + (" <- if every double is a slam, none is an accent: shift one hand by a cut (S7)" if same > SAME[s.meta["difficulty"]][2] else ""))
        t = [{round((x["b"] - s.off) * 4) for x in part if x["c"] == c} for c in (0, 1)]
        pair = 2 * len(t[0] & t[1]) / (len(t[0]) + len(t[1]))
        out.append(f"cuts that sit in doubles {pair:.2f} (whole top maps {of(PAIRED)})"
                   + (" <- both arms do the same job: pair, answer, double (M64)" if pair > PAIRED[s.meta["difficulty"]][2] else ""))
        n, bare = bare_snares(m.notes, s.off, s.score, b0, b1)
        if n >= 6:
            out.append(f"loud snares on 2 and 4 with no cut {len(bare)} of {n} (share in whole top maps {of(SNARE)})"
                       + (": " + ", ".join(f"{x // 16 + 1}.{x % 16 // 4 + 1}.0" for x in bare[:14]) + ("; a choice, or a hole with an arm idle?" if bare else "") if bare else ""))
        out.append(f"exact reversals {ST.reversals(part):.2f} (whole top maps {of(TRUE)})")
        out.append(f"wrist turns of 50° or more {sum(x['rot'] >= 50 for x in part) / len(part):.2f} of swings (whole top maps {of(WRIST)}): some are normal")
    return "\n".join(out)
