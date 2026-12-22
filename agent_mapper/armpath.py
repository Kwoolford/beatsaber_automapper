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
    return rows[-1]["swings"]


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
                a.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=2.6 if bad else 1.8,
                                                                   color="#ff0000" if bad else col, alpha=.85))
                a.text(x0 + .04 * (i % 4), y0, f"{i + 1}" + (f" {s['rot']:.0f}°" if bad else ""), fontsize=8,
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
    sw = swings(s.zip, None)
    p = draw(sw, s.off, a, b, s.dir / f"arms_{a}-{b}.png", f"{s.id} bars {a}-{b}: arm path")
    return text(sw, s.off, s.addr, a, b) + f"\npicture: {p}"
