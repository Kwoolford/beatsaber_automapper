#!/usr/bin/env python
"""Where the music comes back, and what the map does there.

A player learns a song's movements by meeting them again. A typical top map (40 Expert and Expert+ maps, bars with
five cuts or more) returns 11 % of its bars cut for cut, another 6 % mirrored, and reuses an earlier rhythm in 60 %.
Where the music itself comes back they answer nine bars in ten that way. This view lists, per bar, the earlier bar that SOUNDS most like it (drums and harmony on a 16th grid, from the mix)
and how the map answers: `same`, `mirror`, `rhythm` (same times, other cuts) or `new`.
It is a list of chances, not a score: a return may also grow, thin out or be new on purpose. Where another instrument
leads than did there, the line says so: that is the usual good reason for new hands (rule M87).

    python agent_mapper/session.py ID returns [25-40]
    python agent_mapper/session.py MAP.zip returns --diff Expert
"""

from __future__ import annotations

import numpy as np

import mapedit as ME

NEAR = 0.80                 # share of cuts (or of times) in common that still reads as a return
SURE = 0.80                 # below this the bars do not really sound alike
MIRROR = {0: 0, 1: 1, 2: 3, 3: 2, 4: 5, 5: 4, 6: 7, 7: 6, 8: 8}


def bar_features(y: np.ndarray, sr: int, starts: np.ndarray, bar_s: float) -> np.ndarray:
    """One unit vector per bar: attack strength in three bands on 16ths, and chroma on 8ths."""
    import librosa
    hop = 256
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    fr = librosa.fft_frequencies(sr=sr, n_fft=2048)
    db = librosa.amplitude_to_db(S, ref=np.max)
    flux = np.maximum(np.diff(db, axis=1, prepend=db[:, :1]), 0)
    bands = np.stack([flux[(fr >= a) & (fr < b)].mean(0) for a, b in ((0, 150), (150, 2000), (2000, 11000))])
    chroma = librosa.feature.chroma_stft(S=S ** 2, sr=sr, n_fft=2048)
    fps, out = sr / hop, []

    def cells(m, t0, n, pick):
        e = np.clip(((t0 + np.arange(n + 1) * bar_s / n - 0.02) * fps).astype(int), 0, m.shape[1] - 1)
        return np.stack([pick(m[:, a:max(b, a + 1)], axis=1) for a, b in zip(e, e[1:])], 1)

    for t in starts:
        parts = []
        for v in (cells(bands, t, 16, np.max), cells(chroma, t, 8, np.mean)):
            v = v - v.mean(1, keepdims=True) if v.shape[0] == 3 else v - v.mean()
            parts.append(v.ravel() / (np.linalg.norm(v) + 1e-9))
        out.append(np.concatenate(parts) / np.sqrt(2))
    return np.stack(out)


def twins(F: np.ndarray, gap: int = 1) -> list[tuple[int, float] | None]:
    """For each bar (0-based), the earlier bar it sounds most like. Neighbours help: a return is a phrase, not one bar."""
    R = F @ F.T
    n = len(R)
    P = np.array([[np.mean([R[i + d, j + d] for d in (-1, 0, 1) if 0 <= i + d < n and 0 <= j + d < n])
                   for j in range(n)] for i in range(n)])
    out: list = [None]
    for i in range(1, n):
        j = int(np.argmax(P[i, :max(i - gap + 1, 1)]))
        out.append((j, float(R[i, j])))
    return out


RANK = ("same", "mirror", "nearly same", "nearly mirror", "rhythm", "new", "empty")


def best_answer(F: np.ndarray, i: int, twin: int, cells) -> tuple[int, str]:
    """The clearest answer bar i gives to ANY earlier bar that sounds like it: a riff may return from its first
    statement although a later one happens to sound a hair closer. Ties go to the closest twin, then the closest sound."""
    sims = F[:i] @ F[i]
    near = [twin] + [int(j) for j in np.argsort(-sims) if sims[j] >= SURE and j != twin]
    found = [(RANK.index(answer(cells(j), cells(i))), k, j) for k, j in enumerate(near)]
    r, _, j = min(found)
    return j, RANK[r]


def leader(sc: dict, bar: int) -> str:
    """The melody stem the ear follows in a bar (1-based), or '' in near silence."""
    v, k = max((v[bar - 1], k) for k, v in sc["heard"].items() if k not in ("drums", "bass", "sfx"))
    return "" if v < -45 else k


def _share(a: set, b: set) -> float:
    return len(a & b) / max(len(a | b), 1)


def answer(a: set, b: set) -> str:
    """How bar b's cuts answer bar a's: cells are (time, hand, x, y, direction). One cut more or less still counts."""
    if not b:
        return "empty"
    if not a:
        return "new"
    flip = {(t, 1 - c, 3 - x, y, MIRROR.get(d, d)) for t, c, x, y, d in a}
    same, mir = _share(a, b), _share(flip, b)
    if max(same, mir) >= NEAR:
        return ("same" if same >= mir else "mirror") if max(same, mir) == 1 else ("nearly same" if same >= mir else "nearly mirror")
    return "rhythm" if _share({t for t, *_ in a}, {t for t, *_ in b}) >= NEAR else "new"


def map_bars(s, m: ME.Map) -> dict[int, set]:
    bars: dict[int, set] = {}
    for n in m.notes:
        bar, rest = s.addr(n["b"]).split(".", 1)
        bars.setdefault(int(bar), set()).add((rest, n["c"], n["x"], n["y"], n["d"]))
    return bars


def report(s, bars: str | None = None) -> str:
    from stemcache import SR, mix
    import songscore as SS
    sc = s.score
    n = sc["grid"]["n_bars"]
    b0, b1 = s.bar_range(bars) if bars else (1, n)
    F = bar_features(mix(SS.resolve_audio(sc["song"])), SR, np.array([SS.bar_start(sc, b) for b in range(1, n + 1)]),
                     sc["grid"]["bar_s"])
    tw, mb = twins(F), map_bars(s, s.map())
    rows, tally = [], {}
    for b in range(b0, min(b1, n) + 1):
        t = tw[b - 1]
        if t is None or t[1] < SURE or len(mb.get(b, ())) < 1:
            continue
        j, a = best_answer(F, b - 1, t[0], lambda k: mb.get(k + 1, set()))
        tally[a] = tally.get(a, 0) + 1
        rows.append(f"  bar {b:3d} sounds like {j + 1:3d} ({float(F[j] @ F[b - 1]):.2f}): {a}"
                    + (f"   <- {leader(sc, b)} leads now, {leader(sc, j + 1)} led there" if leader(sc, b) != leader(sc, j + 1) else ""))
    k = sum(tally.values())
    head = [f"# {s.id}: {k} bars sound like an earlier one; the map answers "
            + (", ".join(f"{v} {x}" for x, v in sorted(tally.items(), key=lambda q: -q[1])) or "nothing"),
            "# 28 top maps with ten such bars or more answer 80 / 92 / 100 % of them (p10 / median / p90) with the same cuts, "
            "a mirror or the same rhythm (a cut more or less allowed); the lowest answers 52 %. Chances to be recognised, not errors."]
    return "\n".join(head + rows)
