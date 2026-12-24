"""HANDS — which hand plays which sound, and does every handover have a reason?

    session.py ID hands [BARS]

With BARS, one line per bar: what each hand plays, and how often they cut together.
"passed back and forth": single notes of ONE sound going L-R-L-R (4 or more) although one hand could play them, with no beat where both meet.
That needs a reason (M2): another instrument, a new phrase, a shared hit, a run too fast for one hand, or a level where one hand can't play 8ths (Normal, Easy).
The split per 4 bars is only there to show that uneven is normal. Never even it out.
"""

from __future__ import annotations

import collections

import numpy as np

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


def clashes(sw: list[dict], spb: float) -> list[tuple[float, str]]:
    """Where the two sabers want the same space. Rare in top maps (a clap in 7 of 35, one cell a 16th apart in 7 of 35)."""
    s, out = sorted(sw, key=lambda x: x["b"]), []
    for i, a in enumerate(s):
        for b in s[i + 1:i + 4]:
            gap = (b["b"] - a["b"]) * spb
            if a["c"] == b["c"] or gap > .16:
                continue
            l, r = (a, b) if a["c"] == 0 else (b, a)
            (lx, ly), (rx, ry) = l["cells"][0], r["cells"][0]
            cut = ST.key(l)[2] + ST.key(r)[2]          # key() mirrors the left hand: ← means inward for both
            if gap < .02:
                if ly == ry and rx - lx == 1 and cut[0] in "←↙↖" and cut[1] in "←↙↖":
                    out.append((a["b"], "clap"))
                elif lx > rx and ly == ry == 0:
                    out.append((a["b"], "crossed double"))
            elif (lx, ly) == (rx, ry):
                out.append((a["b"], "one cell"))
    return out


def crossings(sw: list[dict], spb: float, reach: float = .75) -> list[tuple[float, int]]:
    """(beat, hand) of low down cuts on the far side of the other arm, which still lies low where it cut last: the staggered X (M119)."""
    out, last = [], {}
    for x in sorted(sw, key=lambda q: q["b"]):
        o = last.get(1 - x["c"])
        if o and .02 < (x["b"] - o["b"]) * spb < reach and x["fore"] and o["fore"] and x["cells"][0][1] == o["cells"][0][1] == 0:
            l, r = (x, o) if x["c"] == 0 else (o, x)
            if l["cells"][0][0] > r["cells"][0][0]:
                out.append((x["b"], x["c"]))
        last[x["c"]] = x
    return out


def _attack(s, k: int, spb: float) -> str:
    """'e.gtr plays there: ' when the guitar or voice attacks on sixteenth k and not on the beat beside it (then the note may be right, M30)."""
    t = lambda q: (q / 4 + s.off) * spb
    beat = round(k / 4) * 4
    for snd in ("e.gtr", "vocals"):
        if IN.attacks(s.score, snd, t(k) - .05, t(k) + .05) and not IN.attacks(s.score, snd, t(beat) - .05, t(beat) + .05):
            return f"{snd} plays there: "
    return ""


def off_the_hit(s, ev: list[tuple[float, set, str]], spb: float) -> list[str]:
    """Strong drum hits (kick with snare, or a crash) with no note, while a note sits a 16th before or after with no drum under it."""
    d: dict[int, set] = {}
    for t, what, *_ in s.score["stems"]["drums"]["hits"]:
        d.setdefault(round((t / spb - s.off) * 4), set()).add(what)
    at = {round((b - s.off) * 4): len(h) for b, h, _ in ev}
    out = []
    for q, w in sorted(d.items()):
        if q % 4 == 0 and ({"kick", "snare"} <= w or "crash" in w) and q not in at:
            near = [k for k in (q - 1, q + 1) if k in at and not d.get(k)]
            out += [f"{s.addr(q / 4 + s.off)} ({_attack(s, k, spb)}{"double" if at[k] == 2 else "note"} at {s.addr(k / 4 + s.off)})" for k in near]
    return out


def cut_while_holding(dat: dict) -> list[tuple[float, int]]:
    """Notes inside an arc of the same hand: the player is told to hold and to cut at once."""
    return sorted({(n["b"], n["c"]) for a in dat["sliders"] for n in dat["colorNotes"]
                   if n["c"] == a["c"] and a["b"] + .02 < n["b"] < a["tb"] - .02})


def share(sw: list[dict], spb: float) -> float:
    """Share of the swings inside L-R-L-R runs of 5 or more, whatever they play (human maps don't name sounds)."""
    return sum(map(len, bounces(moments(sw), spb, 5, False))) / max(len(sw), 1)


def doubles(sw: list[dict]) -> collections.Counter:
    """How often each two-hand cut is used, as 'left  right'."""
    d: dict = {}
    for x in sw:
        d.setdefault(round(x["b"] * 16), {})[x["c"]] = x
    return collections.Counter("  ".join(ST.show(ST.key(v[c]), c) for c in (0, 1)) for v in d.values() if len(v) == 2)


def habits(sw: list[dict]) -> tuple[float, float, float] | None:
    """(share of swings beyond the middle, share of returns from an up-and-out cut that go straight home (10↓ / 20↓), share that take the
    long diagonal across the body (20↘ / 10↙)). Both hands, mirrored so that they read as the left one."""
    over = n = home = across = back = 0
    for c in (0, 1):
        q = [ST.show(ST.key(x), 0).replace(",", "").replace(" ", "") for x in sorted(sw, key=lambda x: x["b"]) if x["c"] == c]
        n += len(q)
        over += sum(k[0] in "23" for k in q)
        for a, b in zip(q, q[1:]):
            if a[-1] == "↖":
                back += 1
                home += b == "10↓"
                across += b == "20↘"
    return (over / n, home / back, across / back) if n >= 40 and back >= 8 else None


def same_openings(s, sw: list[dict], a: int, z: int, least: int = 3) -> list[str]:
    """Runs of bars that open with the same two-hand cut."""
    d: dict = {}
    for x in sw:
        d.setdefault(s.addr(x["b"]), {})[x["c"]] = ST.show(ST.key(x), x["c"])
    out, run = [], []
    for i in range(a, z + 2):
        v = d.get(f"{i}.1.0", {})
        k = "  ".join(v[c] for c in (0, 1)) if len(v) == 2 else None
        if run and k == run[0][1]:
            run.append((i, k))
            continue
        if len(run) >= least:
            out.append(f"{run[0][0]}-{run[-1][0]} ({run[0][1]})")
        run = [(i, k)] if k else []
    return out


def report(s, bars: str | None = None) -> str:
    spb, sw = 60 / s.meta["bpm"], s.swings()
    named = {}
    for n in s.map().dat["colorNotes"]:
        named.setdefault((round(n["b"] * 16), n["c"]), IN.sound(n) or "?")
    if bars:
        lo, hi = s.bar_beats(*s.bar_range(bars))
        lo_hi = (lo, hi)
        part = [x for x in sw if lo - .02 <= x["b"] < hi - .02]
    else:
        part = sw
    snd = lambda x: named.get((round(x["b"] * 16), x["c"]), "?")
    out = []
    if bars:
        a, z = s.bar_range(bars)
        for i in range(a, z + 1):
            lo, hi = s.bar_beats(i, i)
            x = [x for x in part if lo - .02 <= x["b"] < hi - .02]
            both = len(moments(x)) and sum(len(m[1]) == 2 for m in moments(x))
            who = ["LR"[c] + " " + (" ".join(f"{k} x{v}" for k, v in collections.Counter(snd(q) for q in x if q["c"] == c).most_common(3)) or "rests") for c in (0, 1)]
            out.append(f"{i:>3}  {who[0]:34s} {who[1]:34s} meet x{both}")
    ev = moments(part, snd)
    b = bounces(ev, spb)
    out.append("one sound passed back and forth: " + ("; ".join(f"{s.addr(ev[r[0]][0])}-{s.addr(ev[r[-1]][0])} {ev[r[0]][2]} x{len(r)}" for r in b) or "none"))
    c = clashes(part, spb)
    out.append("sabers in each other's way: " + (", ".join(f"{s.addr(b)} {w}" for b, w in c) or "none"))
    held = [(b, c) for b, c in cut_while_holding(s.map().dat) if not bars or lo_hi[0] - .02 <= b < lo_hi[1] - .02]
    out.append("a cut inside the same hand's arc: " + (", ".join(f"{s.addr(b)} {'LR'[c]}" for b, c in held) or "none"))
    out.append("a 16th beside a strong drum hit that has no note: " + (", ".join(off_the_hit(s, ev, spb)) or "none"))
    H = np.percentile([share(r["swings"], 60 / r["bpm"]) for r in ST.load(s.meta["difficulty"]) if len(r["swings"]) > 80], [10, 50, 90])
    out.append(f"notes in L-R-L-R runs, any sound: {share(part, spb):.2f}   top maps {H[0]:.2f} / {H[1]:.2f} / {H[2]:.2f} (whole songs)")
    a, z = (s.bar_range(bars) if bars else (1, int(s.addr(max(x["b"] for x in sw)).split(".")[0])))
    n = doubles(part)
    if sum(n.values()) >= 8:
        k, v = n.most_common(1)[0]
        T = [max(q.values()) / sum(q.values()) for r in ST.load(s.meta["difficulty"]) for q in [doubles(r["swings"])] if sum(q.values()) >= 40]
        out.append(f"commonest double: {k}, {v / sum(n.values()):.2f} of them   top maps {np.percentile(T, 50):.2f}, high end {np.percentile(T, 90):.2f} (whole songs)")
    h = habits(part)
    if h:
        T = np.array([q for r in ST.load(s.meta["difficulty"]) for q in [habits(r["swings"])] if q])
        for name, v, col in zip(("swings beyond the middle", "after an up-and-out cut: straight home (L 1,0 ↓, R 2,0 ↓)",
                                 "after an up-and-out cut: across the body (L 2,0 ↘, R 1,0 ↙)"), h, T.T):
            out.append(f"{name}: {v:.2f}   top maps {np.percentile(col, 10):.2f} / {np.percentile(col, 50):.2f} / {np.percentile(col, 90):.2f}")
    out.append("bars in a row that open with the same double: " + (", ".join(same_openings(s, part, a, z)) or "none"))
    split = []
    for i in range(a, z + 1, 4):
        lo, hi = s.bar_beats(i, min(i + 3, z))
        c = [x["c"] for x in part if lo - .02 <= x["b"] < hi - .02]
        split.append(f"{i}: {c.count(0)}/{c.count(1)}")
    out.append("L/R swings per 4 bars (uneven is fine): " + "  ".join(split))
    return "\n".join(out)
