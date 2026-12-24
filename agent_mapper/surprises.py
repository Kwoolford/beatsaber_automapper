#!/usr/bin/env python
"""SURPRISES: the bars that stand out most from their own map, in the top maps. A reading aid for rule M104, not a score.

    surprises.py [ExpertPlus] [bars per map]

A token = what the arms do at one moment: both cuts if they cut together, otherwise the hand and its cut; `x` = across the
centre. A bar's number is how rare its tokens are in that map. Read the bars it names (`study.py ID a-b`), then the music there.
"""
from __future__ import annotations

import collections
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import strokes as ST  # noqa: E402

SKIP = {"133b", "23571", "4e6f", "47764"}  # kept unopened for blind tests: take an id out once its test is sealed and judged


def cut(s: dict) -> str:
    return ST.ARW[int(((s["dir"] % 360) + 22.5) % 360 // 45)]


def token(h: dict[int, dict]) -> tuple:
    if len(h) == 2:
        return "both", cut(h[0]), cut(h[1]), h[0]["cells"][0][0] > h[1]["cells"][0][0]
    ((c, s),) = h.items()
    return c, cut(s), (s["cells"][0][0] >= 2) == (c == 0)


def bars(r: dict) -> list[tuple[float, int, list]]:
    """(how unusual, bar index from 0, [(beat, token, swings)]) for every bar with four or more moments, rarest first."""
    at: dict = collections.defaultdict(dict)
    for s in r["swings"]:
        at[round(s["b"] * 8)][s["c"]] = s
    ev = [(t / 8, token(h), h) for t, h in sorted(at.items())]
    n = collections.Counter(k for _, k, _ in ev)
    per: dict = collections.defaultdict(list)
    for e in ev:
        per[int(e[0] // 4)].append(e)
    out = [(sum(-math.log(n[k] / len(ev)) for _, k, _ in v) / len(v), q, v) for q, v in per.items() if len(v) >= 4]
    return sorted(out, key=lambda x: (-x[0], x[1]))


def main() -> int:
    diff = sys.argv[1] if len(sys.argv) > 1 else "ExpertPlus"
    top = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    for r in ST.load(diff):
        if r["id"] in SKIP:
            continue
        for score, q, v in bars(r)[:top]:
            row = ["", ""]
            for b, _, h in v:
                i = round((b - 4 * q) * 4)
                for c, s in h.items():
                    x, y = s["cells"][0]
                    row[c] += f" {i // 4 + 1}.{i % 4}:{x}{y}{cut(s)}" + ("+" if len(s["cells"]) > 1 else "")
            print(f"{r['id'][:12]:12} {r['bpm']:5.0f} BPM bar {q + 1:3} ({score:.1f})\n   L{row[0]}\n   R{row[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
