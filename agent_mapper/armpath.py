#!/usr/bin/env python
"""ARM PATH — where each hand goes, swing by swing, so smoothness can be read off a still picture.

`session.py <id> arms 3-8` draws one panel per hand per bar: solid arrow = the cut (entry to exit, as BeatLeader's
analyzer models real players), dotted line = the arm's travel to the next cut, number = order in the bar. A smooth
line of play looks like one stroke going back and forth. RED = the wrist rolls more than 45° from the last cut.
It also prints the swings that roll or travel most, with their addresses.

Rotation is measured from the reverse of the last cut: 0 = a clean back-and-forth. Human Expert+ averages 24°
(p10-p90 18-30°). A roll is a question ("what is it for?"), not an error.

Needs the swingdump build: set SWINGDUMP to swingdump.dll and DOTNET to the dotnet binary (build notes: swingdump/).
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess

REPO = pathlib.Path(__file__).resolve().parent.parent
TP = REPO.resolve().parent / "third_party"
ROLL = 45.0


def swings(path: pathlib.Path, diff: str | None = None) -> list[dict]:
    dll = pathlib.Path(os.environ.get("SWINGDUMP", TP / "swingdump" / "swingdump.dll"))
    net = os.environ.get("DOTNET", str(TP / "dotnet" / "dotnet"))
    if not dll.exists():
        raise FileNotFoundError(f"swingdump is not built ({dll}); see agent_mapper/swingdump")
    r = subprocess.run([net, str(dll), str(path)], capture_output=True, text=True, timeout=90)
    rows = [json.loads(x) for x in r.stdout.splitlines() if x.startswith("{")]
    rows = [x for x in rows if diff in (None, x["diff"])]
    if not rows:
        raise RuntimeError(f"no swings for {diff or 'any difficulty'} in {path}: {r.stderr[-300:]}")
    sw = rows[-1]["swings"]
    back = _file_beats(path, rows[-1]["diff"])
    return [{**x, "b": back(x["b"])} for x in sw] if back else sw


def _file_beats(path: pathlib.Path, diff: str):
    """The analyzer gives a swing's time as seconds x the map's base BPM. With tempo events that is not the note's beat:
    the function that turns it back into one, or None when the map has a single tempo."""
    import zipfile

    import numpy as np
    z = zipfile.ZipFile(path)
    names = {n.lower().rsplit("/", 1)[-1]: n for n in z.namelist()}
    info = json.loads(z.read(names["info.dat"]).decode("utf-8-sig"))
    f = next((b["_beatmapFilename"] for s in info.get("_difficultyBeatmapSets", []) if s["_beatmapCharacteristicName"] == "Standard"
              for b in s["_difficultyBeatmaps"] if b["_difficulty"] == diff), None)
    ev = json.loads(z.read(names[f.lower()]).decode("utf-8-sig")).get("bpmEvents") if f else None
    ev = sorted((e.get("b", 0.0), e["m"]) for e in ev or [] if e.get("m"))
    base = info["_beatsPerMinute"]
    if all(abs(m - base) < 1e-3 for _, m in ev):
        return None
    if ev[0][0] > 0:
        ev.insert(0, (0.0, base))
    ev.append((ev[-1][0] + 9000.0, ev[-1][1]))
    beat, at = [ev[0][0]], [0.0]
    for (b0, m), (b1, _) in zip(ev, ev[1:]):
        beat.append(b1)
        at.append(at[-1] + (b1 - b0) * base / m)
    return lambda b: float(np.interp(b, at, beat))


def text(sw: list[dict], off: float, addr, b0: int, b1: int) -> str:
    x = [s for s in sw if off + (b0 - 1) * 4 - .02 <= s["b"] < off + b1 * 4 - .02]
    if not x:
        return f"bars {b0}-{b1}: no swings"
    out = []
    for c, nm in ((0, "L"), (1, "R")):
        h = [s for s in x if s["c"] == c]
        if h:
            roll = [s for s in h if s["rot"] > ROLL]
            out.append(f"{nm}: {len(h)} swings, mean roll {sum(s['rot'] for s in h) / len(h):.0f}°, over {ROLL:.0f}°: {len(roll)}"
                       + "".join(f"\n   {addr(s['b'])} {'/'.join(f'{int(q[0])},{int(q[1])}' for q in s['cells'])} rolls {s['rot']:.0f}°"
                                 for s in sorted(roll, key=lambda s: s["b"])))
    return "\n".join(out)


def draw(sw: list[dict], off: float, b0: int, b1: int, out: pathlib.Path, title: str = "") -> pathlib.Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = b1 - b0 + 1
    cols = min(n, 6)
    rows = -(-n // cols)
    fig, ax = plt.subplots(rows * 2, cols, figsize=(3.4 * cols, 5.6 * rows), squeeze=False)
    for a in ax.flat:
        a.axis("off")
    for k in range(n):
        lo = off + (b0 + k - 1) * 4 - .02
        for c in (0, 1):
            a = ax[k // cols * 2 + c][k % cols]
            for gx in range(4):
                for gy in range(3):
                    a.add_patch(plt.Rectangle((-1.2 + .6 * gx, -.3 + .6 * gy), .6, .6, fill=False, ec="#cccccc", lw=.7))
            hand = [s for s in sw if s["c"] == c and lo <= s["b"] < lo + 4]
            prev = [s for s in sw if s["c"] == c and s["b"] < lo][-1:]
            col = ("#c02942", "#1f6fb2")[c]
            for i, s in enumerate(hand):
                p = hand[i - 1] if i else (prev[0] if prev else None)
                (x0, y0), (x1, y1) = s["entry"], s["exit"]
                if p:
                    a.plot([p["exit"][0], x0], [p["exit"][1], y0], ls=":", lw=1.1, color="#888888")
                bad = s["rot"] > ROLL
                a.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=(2.6 if bad else 1.8) + 2.4 * (len(s["cells"]) > 1),
                                                                   color="#ff0000" if bad else col, alpha=.85))
                a.text(x0 + .04 * (i % 4), y0, f"{i + 1}" + ("²" if len(s["cells"]) > 1 else "") + (f" {s['rot']:.0f}°" if bad else ""), fontsize=8,
                       color="#ff0000" if bad else "black")
            a.set_xlim(-1.6, 1.6)
            a.set_ylim(-.75, 1.75)
            a.set_aspect("equal")
            a.set_title(f"bar {b0 + k} {'LR'[c]}", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=70)
    plt.close(fig)
    return out


def of_session(s, bars: str) -> str:
    a, b = s.bar_range(bars)
    sw = s.swings()
    p = draw(sw, s.off, a, b, s.dir / f"arms_{a}-{b}.png", f"{s.id} bars {a}-{b}: arm path")
    return text(sw, s.off, s.addr, a, b) + f"\npicture: {p}"
