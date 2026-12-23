#!/usr/bin/env python
"""STROKES — ask the best maps what a hand can do next, and check your own shapes against theirs.

    session.py <id> next 25.1.0 R        where the right hand is before 25.1.0, and what top mappers cut from there
                                         after that much time, with how often you have already used each answer
    session.py <id> shape 1-24           your variety, crossing, sideways cuts, arcs and doubles against the human
                                         range (p10 p50 p90), and the strokes you lean on most
    strokes.py read 2b1bc 71-74 [--diff D]   a human passage as two hand rows, no song analysis needed
    strokes.py rhythm 2144 [--diff D]        one line per bar: the rhythm each hand plays, and the earlier bar it repeats
    strokes.py texture 2144 [--diff D]       a whole human map as one line per 4 bars: density, both-hands share, what stands out
    session.py <id> texture                  the same for your own map: does each section have its own way of moving?
    strokes.py find KIND [--diff D]      human passages to study: solo, stream, sideways, cross, stop, contrary

It widens your options; it never picks for you. "Rare" is not "wrong": a surprise needs a musical reason, not permission.
The corpus is every swing of the maps in data/topmaps (outputs/strokes/top_swings.jsonl; rebuild: strokes.py build).
Everything is stored as a RIGHT hand; the left is mirrored.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
CORPUS = REPO / "outputs" / "strokes" / "top_swings.jsonl"
ARW = "→↗↑↖←↙↓↘"
MIR = dict(zip(ARW, "←↖↑↗→↘↓↙"))
GAPS = ((0, .16, "16ths, under 0.16 s"), (.16, .3, "0.16-0.3 s"), (.3, .6, "0.3-0.6 s"), (.6, 9e9, "over 0.6 s"))


def _bpm(path: str) -> float:
    z = zipfile.ZipFile(REPO / path)
    return json.loads(z.read(next(n for n in z.namelist() if n.lower() == "info.dat")).decode("utf-8-sig"))["_beatsPerMinute"]


def load(diff: str) -> list[dict]:
    rows = [json.loads(x) for x in CORPUS.read_text().splitlines()]
    rows = [r for r in rows if r["diff"] == diff]
    for r in rows:
        r["bpm"] = _bpm(r["map"])
        r["id"] = pathlib.Path(r["map"]).name.split("_")[0]
    return rows


def key(s: dict) -> tuple[int, int, str]:
    """(lane, row, cut) of a swing as a right hand. The cut is the modelled one, to the nearest 45°."""
    x, y = int(s["cells"][0][0]), int(s["cells"][0][1])
    a = ARW[int(((s["dir"] % 360) + 22.5) % 360 // 45)]
    return (x, y, a) if s["c"] else (3 - x, y, MIR[a])


def show(k: tuple, c: int) -> str:
    x, y, a = k
    return f"{x},{y} {a}" if c else f"{3 - x},{y} {MIR[a]}"


def gap(sec: float) -> int:
    return next(i for i, (lo, hi, _) in enumerate(GAPS) if lo <= sec < hi)


def table(rows: list[dict]) -> dict:
    t: dict = defaultdict(lambda: defaultdict(set))
    n: dict = defaultdict(Counter)
    for r in rows:
        for c in (0, 1):
            h = [s for s in r["swings"] if s["c"] == c]
            for p, q in zip(h, h[1:]):
                k = (key(p), gap((q["b"] - p["b"]) * 60 / r["bpm"]))
                n[k][key(q)] += 1
                t[k][key(q)].add(r["id"])
    return {k: [(q, v, len(t[k][q])) for q, v in n[k].most_common()] for k in n}


def nxt(s, addr: str, hand: str) -> str:
    import armpath as AP
    c = 1 if hand.upper() == "R" else 0
    b = s.beat(addr)
    sw = s.swings()
    h = [x for x in sw if x["c"] == c]
    prev = [x for x in h if x["b"] < b - .02][-1:]
    if not prev:
        return "this hand has not played yet: start wherever the phrase wants"
    p = prev[0]
    sec = (b - p["b"]) * s.spb
    other = [x for x in sw if x["c"] != c and x["b"] < b + .02][-1:]
    out = [f"{hand.upper()} last cut {show(key(p), c)} at {s.addr(p['b'])}, {sec:.2f} s before; next is a {'backhand' if p['fore'] else 'forehand'}"]
    if other:
        o = other[0]
        out.append(f"other hand: {show(key(o), 1 - c)} at {s.addr(o['b'])}" + (" (same moment)" if abs(o["b"] - b) < .02 else ""))
    mine = Counter(key(x) for x in h)
    rows = table(load(s.meta["difficulty"])).get((key(p), gap(sec)), [])
    tot = sum(v for _, v, _ in rows)
    out.append(f"top maps from here, {GAPS[gap(sec)][2]}: {tot} times")
    for q, v, m in rows[:14]:
        if v < 3 and tot > 60:
            break
        out.append(f"   {show(q, c):8s} {v / tot:5.0%}  in {m} maps   you have used this cut {mine[q]}x")
    return "\n".join(out)


def doubles(sw: list[dict]) -> tuple[int, int, int]:
    """Cuts both hands make at once: (both up or both down, one up and one down, at least one flat)."""
    rise = lambda x: x["exit"][1] - x["entry"][1]  # noqa: E731
    right = sorted((x for x in sw if x["c"] == 1), key=lambda x: x["b"])
    t = np.array([x["b"] for x in right])
    n = [0, 0, 0]
    for x in sw:
        if x["c"] == 0 and len(t):
            i = int(np.abs(t - x["b"]).argmin())
            if abs(t[i] - x["b"]) < .03:
                a, b = rise(x), rise(right[i])
                n[2 if min(abs(a), abs(b)) < .35 else 0 if a * b > 0 else 1] += 1
    return tuple(n)


def low_alone(sw: list[dict]) -> list[int]:
    """Lane of every low cut one hand makes alone, seen from that hand: 0 its outer lane, 1 its inner lane, 2 across the centre."""
    t = {c: np.array([x["b"] for x in sw if x["c"] == c]) for c in (0, 1)}
    out = []
    for x in sw:
        col, row = np.mean(np.array(x["cells"], float), 0)
        other = t[1 - x["c"]]
        if row < .75 and not (len(other) and np.abs(other - x["b"]).min() < .03):
            out.append(int(np.clip(round(3 - col if x["c"] else col), 0, 2)))
    return out


def along(sw: list[dict], spb: float, within: float = .8) -> list[tuple[float, dict]]:
    """Per swing (at most `within` s after the same hand's last): how many cells the hand moves in the direction it then cuts.
    Below zero the note lies behind its own cut: the hand must go past it and come back, a HOOK. Top Expert+ maps: 0 % of
    swings under -0.5 in the median map, 2 % at the 90th percentile. The intro its player rated 1.5 of 10 had 33 %."""
    out = []
    for c in (0, 1):
        h = sorted((x for x in sw if x["c"] == c), key=lambda x: x["b"])
        for a, b in zip(h, h[1:]):
            if (b["b"] - a["b"]) * spb <= within:
                d = np.subtract(b["exit"], b["entry"])
                step = np.mean(b["cells"], 0) - np.mean(a["cells"], 0)
                out.append((float(np.dot(step, d / (np.hypot(*d) + 1e-9))), b))
    return out


def reversals(sw: list[dict]) -> float:
    """Share of cuts that are the exact opposite of the same hand's cut before (within 1.5 beats). A straight
    down between two slants is 45 degrees off twice, and feels like a twist instead of a swing back."""
    hit = []
    for c in (0, 1):
        h = [(s["b"], key(s)[2]) for s in sw if s["c"] == c]
        hit += [(ARW.index(a) + 4) % 8 == ARW.index(b) for (t, a), (u, b) in zip(h, h[1:])
                if u - t < 1.5 and a in ARW and b in ARW]
    return float(np.mean(hit)) if hit else np.nan


def feats(sw: list[dict], arcs: int | None = None) -> dict[str, float]:
    K = [[key(s) for s in sw if s["c"] == c] for c in (0, 1)]
    allk = K[0] + K[1]
    T = [{round(s["b"], 2): s for s in sw if s["c"] == c} for c in (0, 1)]
    both = set(T[0]) & set(T[1])
    top = Counter(allk).most_common(6)
    f = {"same cut as two swings ago": np.mean([k[i] == k[i - 2] for k in K for i in range(2, len(k))] or [np.nan]),
         "six favourite cuts, share": sum(v for _, v in top) / max(len(allk), 1),
         "different cuts per 100 swings": np.nan,
         "crossing the centre": np.mean([k[0] <= 1 for k in allk]),
         "sideways cuts": np.mean([k[2] in "←→" for k in allk]),
         "top row": np.mean([k[1] == 2 for k in allk]),
         "swings in doubles": 2 * len(both) / max(len(sw), 1),
         "opposite doubles": np.mean([T[0][t]["fore"] != T[1][t]["fore"] for t in both]) if both else np.nan,
         "exact reversals": reversals(sw),
         "mean wrist roll (deg)": np.mean([s["rot"] for s in sw])}
    if len(allk) >= 100:
        w = [len(set(allk[i:i + 100])) for i in range(0, len(allk) - 99, 50)]
        f["different cuts per 100 swings"] = float(np.mean(w))
    if arcs is not None:
        f["arcs per 100 notes"] = 100 * arcs / max(len(sw), 1)
    return f


def shape(s, bars: str) -> str:
    import armpath as AP
    b0, b1 = s.bar_range(bars)
    lo, hi = s.bar_beats(b0, b1)
    sw = [x for x in s.swings() if lo - .02 <= x["b"] < hi - .02]
    if len(sw) < 12:
        return "too few swings in these bars"
    arcs = sum(lo - .02 <= a["b"] < hi - .02 for a in s.map().dat["sliders"])
    mine = feats(sw, arcs)
    # human windows of the same length, so a short passage is compared with short passages
    W = defaultdict(list)
    for r in load(s.meta["difficulty"]):
        n = max(len(sw), 12)
        x = r["swings"]
        for i in range(0, max(len(x) - n + 1, 1), max(n, 40)):
            for k, v in feats(x[i:i + n]).items():
                W[k].append(v)
    out = [f"bars {b0}-{b1}: {len(sw)} swings, against human passages of the same length", f"{'':34s}{'you':>6} {'p10':>6} {'p50':>6} {'p90':>6}"]
    for k, v in mine.items():
        h = W.get(k)
        if v != v:
            continue
        if not h or np.isnan(h).all():
            out.append(f"{k:34s}{v:6.1f}   (v3 maps, whole song: 3.9 / 6.2 / 12.8)")
            continue
        p = np.nanpercentile(h, [10, 50, 90])
        out.append(f"{k:34s}{v:6.2f} {p[0]:6.2f} {p[1]:6.2f} {p[2]:6.2f}" + ("  <- outside" if not p[0] <= v <= p[2] else ""))
    # the vocabulary gap: cuts the top maps use that these bars never do, most common first (right-hand view, mirrored for L)
    hum, mine_k = Counter(), Counter(key(x) for x in sw)
    maps = defaultdict(set)
    for r in load(s.meta["difficulty"]):
        for x in r["swings"]:
            hum[key(x)] += 1
            maps[key(x)].add(r["id"])
    n = sum(hum.values())
    miss = [(k, v) for k, v in hum.most_common(40) if v / n >= .006 and mine_k[k] <= .15 * v / n * len(sw)]
    out.append("hardly used here, R / L (share in top maps, how many maps): " + ", ".join(
        f"{show(k, 1)} / {show(k, 0)} ({v / n:.1%}, {len(maps[k])})" for k, v in miss[:14]))
    for c in (0, 1):
        t = Counter(key(x) for x in sw if x["c"] == c).most_common(5)
        out.append(f"{'LR'[c]} leans on: " + ", ".join(f"{show(k, c)} x{v}" for k, v in t))
    return "\n".join(out)


def find(kind: str, diff: str, skip: list[str]) -> str:
    out = []
    for r in load(diff):
        if r["id"] in skip:
            continue
        bars = defaultdict(list)
        for s in r["swings"]:
            bars[int((s["b"] + .06) // 4) + 1].append(s)
        best = []
        for b in range(1, max(bars) - 1):
            x = bars.get(b, []) + bars.get(b + 1, [])
            if kind == "stop":
                if len(bars.get(b, [])) >= 8 and len(bars.get(b + 1, [])) <= 2 and len(bars.get(b + 2, [])) >= 6:
                    best.append((len(bars[b]), b))
                continue
            if len(x) < 6:
                continue
            R = np.mean([s["c"] for s in x])
            t = [round(s["b"], 2) for s in x]
            v = {"solo": abs(R - .5) * 2 if len(x) >= 7 else 0,
                 "stream": len(set(t)) / 32,
                 "sideways": np.mean([key(s)[2] in "←→" for s in x]),
                 "cross": np.mean([key(s)[0] <= 1 for s in x]),
                 "contrary": 0.0}[kind]
            if kind == "contrary":
                T = [{round(s["b"], 2): s["fore"] for s in x if s["c"] == c} for c in (0, 1)]
                bo = set(T[0]) & set(T[1])
                v = np.mean([T[0][q] != T[1][q] for q in bo]) if len(bo) >= 5 else 0
            best.append((v, b))
        floor = {"solo": .99, "stream": .85, "sideways": .3, "cross": .5, "contrary": .9, "stop": 0}[kind]
        good = sorted((q for q in best if q[0] >= floor), reverse=True)[:4]
        if good:
            out.append(f"{r['id']:7s} bars " + ", ".join(f"{b}-{b + 1}" for _, b in sorted(good, key=lambda q: q[1])))
    return "\n".join(out) + "\n# read one: study.py <id> <bars> --diff " + diff + "   (bars count from the map's beat 0)"


def read(sid: str, bars: str, diff: str) -> str:
    """Two rows per bar, 16th cells from the map's beat 0; cuts are as swung (nearest 45°), F/B = forehand/backhand."""
    r = next((q for q in load(diff) if q["id"] == sid), None)
    if r is None:
        return f"no {diff} for {sid}"
    b0, _, b1 = bars.partition("-")
    out = [f"{sid} {diff} {r['bpm']:g} BPM"]
    for b in range(int(b0), int(b1 or b0) + 1):
        rows = [["·"] * 16, ["·"] * 16]
        for s in r["swings"]:
            i = int(round((s["b"] - 4 * (b - 1)) * 4))
            if 0 <= i < 16:
                rows[s["c"]][i] = show(key(s), s["c"]).replace(",", "").replace(" ", "") + ("F" if s["fore"] else "B")
        out += [f"bar {b}"] + [f"  {'LR'[c]} " + "".join((("|" if i % 4 == 0 else "") + x).ljust(6) for i, x in enumerate(rows[c])) for c in (0, 1)]
    return "\n".join(out)


def texture(sw: list[dict], bpb: int = 4, step: int = 4) -> str:
    """One line per `step` bars. Together = share of swings with both hands at once; L/R = who plays more."""
    bars = defaultdict(list)
    for s in sw:
        bars[int((s["b"] + .06) // (bpb * step))].append(s)
    out = [f"{'bars':>9} {'per bar':>8}  {'':16s} {'together':>8} {'opposite':>8} {'cross':>6} {'side':>5} {'top':>5}  hands   swings in each bar"]
    for i in range(max(bars) + 1):
        x = bars.get(i, [])
        lab = f"{i * step + 1}-{(i + 1) * step}"
        per = [sum(int((s["b"] + .06) // bpb) == i * step + j for s in x) for j in range(step)]
        if len(x) < 3:
            out.append(f"{lab:>9} {len(x) / step:8.1f}  (rest)")
            continue
        f = feats(x)
        r = np.mean([s["c"] for s in x])
        who = "R leads" if r > .62 else "L leads" if r < .38 else "even"
        op = f["opposite doubles"]
        out.append(f"{lab:>9} {len(x) / step:8.1f}  {'#' * min(16, round(len(x) / step)):16s} {f['swings in doubles']:8.0%} "
                   f"{'-' if op != op else format(op, '.0%'):>8} {f['crossing the centre']:6.0%} {f['sideways cuts']:5.0%} {f['top row']:5.0%}  {who:8s}" + " ".join(f"{q:2d}" for q in per))
    n = np.array([len(bars.get(i, [])) for i in range(max(bars) + 1)], float)[1:-1]
    if len(n) >= 6:
        run = best = end = 1
        for i in range(1, len(n)):
            run = run + 1 if abs(n[i] - n[i - 1]) <= .15 * max(n[i - 1], 1) else 1
            if run > best:
                best, end = run, i + 1
        a = (end - best + 1) * step + 1
        out.append(f"contrast between phrases: {n.std() / max(n.mean(), 1e-9):.2f} (human Expert+ over the same time span: 0.10 / 0.19 / 0.31)  "
                   f"longest stretch without a change of density: bars {a}-{a + best * step - 1}")
    return "\n".join(out)


def rhythm(sw: list[dict], bpb: int = 4) -> str:
    """One line per bar: which 16ths are cut and by whom, and the earlier bar with the same rhythm.

    B both hands, L, R, · nothing. `= 12` the same rhythm and hands as bar 12, `~ 12` mirrored hands, `- 12` the same rhythm in other hands."""
    bars = defaultdict(set)
    for s in sw:
        q = round(s["b"] * 4)
        bars[q // (4 * bpb)].add((q % (4 * bpb), s["c"]))
    out, seen, n, same, either = [], [], 0, 0, 0
    for k in range(max(bars) + 1):
        a = bars.get(k, set())
        row = "".join("B" if {(i, 0), (i, 1)} <= a else "L" if (i, 0) in a else "R" if (i, 1) in a else "·" for i in range(4 * bpb))
        ref = ""
        if len(a) >= 5:
            m, e = {(p, 1 - c) for p, c in a}, {p for p, _ in a}
            hit = next((("=", j) for j, b in reversed(seen) if b == a), None) or next((("~", j) for j, b in reversed(seen) if b == m), None)
            alt = next((("-", j) for j, b in reversed(seen) if {p for p, _ in b} == e), None)
            n, same, either = n + 1, same + bool(hit), either + bool(hit or alt)
            ref = "{} {}".format(*((hit or alt)[0], (hit or alt)[1] + 1)) if hit or alt else ""
            seen.append((k, a))
        out.append(f"{k + 1:4d}  " + " ".join(row[i:i + 4] for i in range(0, 4 * bpb, 4)) + f"  {ref}")
    out.append(f"bars whose rhythm came before: same hands or mirrored {same / max(n, 1):.0%} (human Expert+ 9 / 39 / 54), any hands {either / max(n, 1):.0%} (31 / 62 / 80)")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["find", "read", "texture", "rhythm", "build"])
    ap.add_argument("kind", nargs="?", help="find: solo stream sideways cross stop contrary; read/texture: the map id")
    ap.add_argument("bars", nargs="?")
    ap.add_argument("--diff", default="ExpertPlus")
    ap.add_argument("--skip", nargs="*", default=[], help="ids to leave out (songs still to be blind-tested)")
    a = ap.parse_args()
    if a.cmd == "build":
        import armpath as AP
        zips = sorted(str(p.relative_to(REPO)) for p in (REPO / "data" / "topmaps").glob("*.zip"))
        r = subprocess.run([str(AP.TP / "dotnet" / "dotnet"), str(AP.TP / "swingdump" / "swingdump.dll"), *zips], cwd=REPO, capture_output=True, text=True)
        CORPUS.parent.mkdir(parents=True, exist_ok=True)
        CORPUS.write_text(r.stdout)
        print(f"{len(r.stdout.splitlines())} difficulties")
    elif a.cmd == "texture":
        r = next(q for q in load(a.diff) if q["id"] == a.kind)
        print(f"{a.kind} {a.diff} {r['bpm']:g} BPM")
        print(texture(r["swings"]))
    elif a.cmd == "rhythm":
        r = next(q for q in load(a.diff) if q["id"] == a.kind)
        print(f"{a.kind} {a.diff} {r['bpm']:g} BPM")
        print(rhythm(r["swings"]))
    elif a.cmd == "read":
        print(read(a.kind, a.bars, a.diff))
    else:
        print(find(a.kind, a.diff, a.skip))
    return 0


if __name__ == "__main__":
    sys.exit(main())
