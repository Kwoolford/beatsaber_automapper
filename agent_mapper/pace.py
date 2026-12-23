#!/usr/bin/env python
"""PACE: the whole map on one page, one line per bar, to judge peaks and valleys against the song.

    session.py <id> pace [17-24]      time, loudness, swings, doubles, each hand's 16th rhythm, who leads the song

A pair of eight-bar passages cannot show this. In one a judge preferred the busier verse, "clear", and changed the
verdict once they saw the whole song. Give this sheet to any reader who has to choose between two densities.
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def _headers(song: str) -> dict[int, tuple[str, str, str]]:
    """bar -> (time, loudness, spotlight), from the song score's bar headers."""
    out = subprocess.run([sys.executable, str(HERE / "songscore.py"), song, "--bars", "1-999"], capture_output=True, text=True, check=True).stdout
    got = {}
    for line in out.splitlines():
        if not line.startswith("── bar "):
            continue
        part = [p.strip(" ─") for p in line[3:].split(" · ")]
        i = next(i for i, p in enumerate(part) if p.startswith("loudness "))
        got[int(part[0].split()[1])] = (part[1], part[i].split()[1], " · ".join(part[i + 1:]))
    return got


def report(s, bars: str | None = None) -> str:
    hand: dict[int, tuple[set, set]] = {}
    for n in s.map().notes:
        bar, beat, sub = s.addr(n["b"]).split(".")[:3]
        hand.setdefault(int(bar), (set(), set()))[n["c"]].add((int(beat) - 1) * 4 + int(sub[0]))
    b0, b1 = s.bar_range(bars) if bars else (1, 10**6)
    out = ["bar  time   loud  swings doubles  left rhythm         right rhythm        who the ear follows"]
    for bar, (time, loud, lead) in sorted(_headers(s.meta["song"]).items()):
        if not b0 <= bar <= b1:
            continue
        L, R = hand.get(bar, (set(), set()))
        rows = [" ".join("".join("x" if q + j in h else "." for j in range(4)) for q in (0, 4, 8, 12)) for h in (L, R)]
        out.append(f"{bar:3}  {time:6} {loud}  {len(L) + len(R):3} {len(L & R):5}     {rows[0]}  {rows[1]}  {lead}")
    return "\n".join(out)
