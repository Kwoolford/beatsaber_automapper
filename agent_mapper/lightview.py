#!/usr/bin/env python
"""LIGHT VIEW — read a light show on the song's grid, a top human map's or your own.

    session.py <id> lights 41-44                      # your show under the drum and lead rows
    python agent_mapper/lightview.py 1f913 25-28      # a human map's (data/topmaps), --diff Expert if it has no Expert+
    python agent_mapper/lightview.py 1f913 texture    # events per beat for each 4 bars: where the show breathes

Cells: o on · F flash · f fade · t glide to · x off, then the colour L / R / W (white). spin ring turn, zoom ring zoom, number = laser speed.
`+` after a cell: more events inside that 16th. Only the classic light events are read; v3 group lighting (Weave, Pyro, Lizzo ...) is counted, not drawn.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import zipfile
from collections import defaultdict

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
VAL = {0: "x", **{i + k: s + c for i, c in ((0, "R"), (4, "L"), (8, "W")) for k, s in ((1, "o"), (2, "F"), (3, "f"), (4, "t"))}}
ROWS = ((0, "back"), (1, "ring"), (2, "left"), (3, "right"), (4, "center"), (8, "spin"), (9, "zoom"), (12, "lspeed"), (13, "rspeed"), (5, "boost"))


def events(d: dict, k: float = 1.0) -> tuple[list[tuple], int]:
    """[(beat, group, value, brightness)] in score beats, and the number of v3 group events that are not drawn."""
    if "_events" in d:
        ev = [(e["_time"] * k, e["_type"], e["_value"], e.get("_floatValue", 1)) for e in d["_events"]]
    else:
        ev = [(e.get("b", 0) * k, e.get("et", 0), e.get("i", 0), e.get("f", 1)) for e in d.get("basicBeatmapEvents", [])]
        ev += [(e.get("b", 0) * k, 5, int(e.get("o", False)), 1) for e in d.get("colorBoostBeatmapEvents", [])]
    grp = sum(len(d.get(g, [])) for g in ("lightColorEventBoxGroups", "lightRotationEventBoxGroups", "lightTranslationEventBoxGroups"))
    return sorted(ev, key=lambda e: e[0]), grp


def grid(ev: list[tuple], off: float, bars: tuple[int, int], rows: dict[int, list[str]] | None = None) -> str:
    cells = defaultdict(list)
    for b, t, v, f in ev:
        q = round((b - off) * 4 - 1e-4)
        cells[t, q].append("spin" if t == 8 else "zoom" if t == 9 else ("on" if v else "off") if t == 5 else str(v) if t in (12, 13)
                           else VAL.get(v, "?") + ("" if f >= .95 or not v else f"{f:.1f}"[1:]))
    out = []
    for bar in range(bars[0], bars[1] + 1):
        out.append(f"── bar {bar} " + "─" * 60)
        out += (rows or {}).get(bar, [])
        for t, name in ROWS:
            c = [cells.get((t, (bar - 1) * 16 + i), []) for i in range(16)]
            if any(c):
                out.append(f"{name:8s} " + "".join(f"{(x[0] + ('+' if len(x) > 1 else '')) if x else '·':5s}" for x in c))
    return "\n".join(out)


def texture(ev: list[tuple], off: float, step: int = 4) -> str:
    n, kinds = defaultdict(int), defaultdict(lambda: defaultdict(int))
    for b, t, v, _ in ev:
        i = int((b - off + 1e-3) // (4 * step))
        if t in (0, 1, 2, 3, 4):
            n[i] += 1
            kinds[i][VAL.get(v, "?")[0]] += 1
        elif t in (8, 9):
            kinds[i]["spin/zoom"] += 1
    if not n:
        return "no classic light events"
    hi = max(n.values())
    return "\n".join(f"{max(i, 0) * step + 1:4d}-{(i + 1) * step:<4d} {n[i] / (4 * step):5.1f}/beat {'#' * round(24 * n[i] / hi):24s} "
                     + " ".join(f"{k} {v}" for k, v in sorted(kinds[i].items(), key=lambda q: -q[1])) for i in range(min(n), max(n) + 1))


def song_rows(s, bars: tuple[int, int], keep=("drums", "vocals", "e.gtr", "keys")) -> dict[int, list[str]]:
    """The score's drum and lead rows, spaced to the light grid."""
    import songscore as SS
    out, bar = defaultdict(list), None
    for ln in SS.bars_text(s.score, bars[0], bars[1]).splitlines():
        if ln.startswith("── bar "):
            bar = int(ln.split()[2])
        elif bar and ln.split(" ")[0] in keep:
            out[bar].append(f"{ln[:8]:8s} " + "".join(f"{ln[11 + 6 * i:11 + 6 * i + 5].strip():5s}"[:5] for i in range(16)))
    return out


def of_session(s, spec: str) -> str:
    ev, _ = events(s.map().dat)
    if spec == "texture":
        import numpy as np
        N = np.array(sorted({n["b"] for n in s.map().notes}))
        lit = np.array(sorted({round(b, 3) for b, t, v, _ in ev if t <= 4 and v}))
        if not len(lit):
            return "no lights yet"
        dark = [s.addr(b) for b in N if np.abs(lit - b).min() > .03]
        off = [s.addr(b) for b in lit if np.abs(N - b).min() > .03]
        one = [len({t for b, t, v, _ in ev if t <= 4 and v and abs(b - x) < .01}) for x in lit]
        return (texture(ev, s.off) + f"\nnotes lit {1 - len(dark) / len(N):.0%} (human 64 / 85 / 100) · lights on a note {1 - len(off) / len(lit):.0%} (36 / 90 / 99) · "
                f"one group {np.mean(np.array(one) == 1):.0%} (34 / 62 / 80) · all five {np.mean(np.array(one) == 5):.0%} (0 / 5 / 30)\n"
                f"notes left dark: {' '.join(dark) or 'none'}\nlights with no note: {' '.join(off) or 'none'}")
    b = s.bar_range(spec)
    return grid(ev, s.off, b, song_rows(s, b))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map")
    ap.add_argument("bars", help="a-b, or texture")
    ap.add_argument("--diff", default="ExpertPlus")
    a = ap.parse_args()
    import study
    try:
        s = study.Study(a.map, a.diff)
        src, off, k = s.src, s.off, s.k
    except FileNotFoundError:                       # no score for this song: the map's own beats, no song rows
        s, off, k = None, 0.0, 1.0
        src = next((HERE.parent / "data" / "topmaps").glob(f"{a.map}*.zip"))
    z = zipfile.ZipFile(src)
    info = json.loads(z.read(next(n for n in z.namelist() if n.lower() == "info.dat")).decode("utf-8-sig"))
    st = next(x for x in info["_difficultyBeatmapSets"] if x["_beatmapCharacteristicName"] == "Standard")
    f = next(b["_beatmapFilename"] for b in st["_difficultyBeatmaps"] if b["_difficulty"] == a.diff)
    ev, grp = events(json.loads(z.read(f).decode("utf-8-sig")), k)
    print(f"{a.map} {a.diff} · {info['_environmentName']} · {len(ev)} classic events" + (f" · {grp} v3 group events NOT drawn" if grp else ""))
    if a.bars == "texture":
        print(texture(ev, off))
    else:
        lo, _, hi = a.bars.partition("-")
        b = int(lo), int(hi or lo)
        print(grid(ev, off, b, song_rows(s, b) if s else None))
    return 0


if __name__ == "__main__":
    sys.exit(main())
