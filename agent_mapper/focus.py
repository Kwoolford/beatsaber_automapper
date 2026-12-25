#!/usr/bin/env python
"""RETIRED 2026-12-24, use hear.py. Kept only as the old yardstick for ear_score.py and ear_follow.py: its marks follow human maps worse
than the plain mix does (0.75 against 0.80; hear.py 0.88).

FOCUS — what matters most in each bar, where exactly it hits, and whether the map plays it.

    python agent_mapper/focus.py SONG [--bars 25-38]       # before a note is placed: the song's journey, then its bars
    session.py ID focus [25-38]                            # the same, with the map's cuts underneath

Without bars: one line per stretch with the same leader (who leads, how loud it is against its own peak, who enters or leaves).
With bars: the three loudest instruments of each bar, and under them the 16ths where the leader and the drums really strike,
measured on the separated audio (a transcription drops notes in fast runs, this does not):
    #  a strong attack     +  a clear one     .  a weak one     (blank) nothing
With a map, the row `cuts` shows what the hands do and `open` lists the leader's clear attacks that have no cut.

It describes; the mapper decides. Which sounds to play, and how many, depends on what the player asked for (dense or light, tune or
beat). What must not happen is leaving the leader out without having decided to.
"""
from __future__ import annotations

import argparse
import functools
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import songscore as SS  # noqa: E402

HOP = 128
TUNE = [k for k in SS.ORDER if k not in ("drums", "bass", "sfx")]


def flux(y: np.ndarray, sr: int) -> np.ndarray:
    """Attack strength per frame: how much louder each pitch band gets, in dB, against the loudest it was just before."""
    import librosa
    m = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=HOP, n_mels=64, fmin=80)
    d = librosa.power_to_db(m, ref=max(float(m.max()), 1e-9), top_db=60)
    before = np.maximum(np.pad(d, ((0, 0), (3, 0)), mode="edge")[:, :-3], np.pad(d, ((0, 0), (5, 0)), mode="edge")[:, :-5])
    return np.maximum(d - before, 0).mean(0)


def loud(y: np.ndarray, sr: int, edges: list[float]) -> np.ndarray:
    return np.array([10 * np.log10(np.mean(y[int(a * sr):int(b * sr)] ** 2) + 1e-10) if b * sr <= len(y) + sr else -100.0
                     for a, b in zip(edges, edges[1:])])


@functools.lru_cache(maxsize=2)
def hear(song: str) -> dict:
    from stemcache import SR, stems_deformer
    sc = SS.load(song)
    st = {k: np.asarray(v, np.float32) for k, v in stems_deformer(pathlib.Path(SS.resolve_audio(song))).items() if k in SS.ORDER}
    n = SS.bar_of(sc, sc["dur"])
    edges = [SS.bar_start(sc, b) for b in range(1, n + 2)]
    edges[0] = max(edges[0], 0.0)
    return {"sc": sc, "sr": SR, "st": st, "edges": edges, "db": {k: loud(y, SR, edges) for k, y in st.items()}, "flux": {}}


def cells(h: dict, k: str, bar: int, sub: int = 4) -> list[float]:
    """Attack strength of instrument k on each 16th of the bar, 1.0 = a strong attack for this instrument in this song."""
    if k not in h["flux"]:
        f = flux(h["st"][k], h["sr"])
        pk = f[1:-1][(f[1:-1] >= f[:-2]) & (f[1:-1] > f[2:]) & (f[1:-1] > 0.5)]
        h["flux"][k] = f / (np.percentile(pk, 85) if len(pk) else 1.0)
    f, sc = h["flux"][k], h["sc"]
    t0, t1 = SS.bar_start(sc, bar), SS.bar_start(sc, bar + 1)
    c = (t1 - t0) / (4 * sub)
    out = []
    for i in range(4 * sub):
        t = t0 + i * c
        a, b = int((t - 0.4 * c) * h["sr"] / HOP), int((t + 0.5 * c) * h["sr"] / HOP)
        w = f[max(a, 0):max(b, 0)]
        out.append(float(w.max()) if len(w) else 0.0)
    return out


def ranked(h: dict, bar: int) -> list[tuple[str, float]]:
    r = [(k, float(h["db"][k][bar - 1])) for k in TUNE if k in h["db"]]
    return sorted(r, key=lambda x: -x[1])


def change(h: dict, k: str, bar: int) -> str:
    """Enters, leaves, grows: this bar against the two before it."""
    v = h["db"][k]
    if bar < 2:
        return ""
    was, now, peak = float(max(v[max(bar - 3, 0):bar - 1])), float(v[bar - 1]), float(np.percentile(v, 95))
    if now > peak - 12 and now - was >= 9:
        return "ENTERS"
    if was > peak - 12 and now - float(v[bar - 2]) <= -9:
        return "LEAVES"
    return f"grows {now - was:+.0f} dB" if now > peak - 18 and now - was >= 3 else ""


def mark(x: float) -> str:
    return "#" if x >= 0.8 else "+" if x >= 0.45 else "." if x >= 0.25 else " "


def row(cs) -> str:
    return "|".join("".join(f"{c}" for c in cs[i:i + 4]) for i in range(0, len(cs), 4))


def journey(h: dict) -> str:
    sc, n = h["sc"], len(h["edges"]) - 1
    rows, prev = [], None
    for b in range(1, n + 1):
        top = ranked(h, b)
        lead = top[0][0]
        # keep the leader while it stays within 2 dB of the loudest: a tie is not a change
        if prev and dict(top)[prev] >= top[0][1] - 2:
            lead = prev
        # only what a player would notice: near the leader's level in the bar where it was still (or already) playing
        near = {"ENTERS": b, "LEAVES": max(b - 1, 1)}
        ev = [f"{SS.SHORT[k]} {c}" for k in h["db"] if k != "sfx" and (c := change(h, k, b)) in near
              and h["db"][k][near[c] - 1] >= ranked(h, near[c])[0][1] - 10]
        if lead != prev or ev:
            rows.append([b, b, lead, ev, []])
        rows[-1][1] = b
        rows[-1][4].append(float(h["db"][lead][b - 1] - np.percentile(h["db"][lead], 95)))
        prev = lead
    out = ["The song's journey: who leads, how loud against its own loudest bars (0 = as loud as it gets), and what enters or leaves."]
    for a, b, k, ev, lv in rows:
        grow = f"{lv[0]:+.0f} -> {lv[-1]:+.0f} dB" if len(lv) > 1 else f"{lv[0]:+.0f} dB"
        out.append(f"{a:3d}-{b:<3d} {SS._mmss(SS.bar_start(sc, a)):>7s}  {SS.SHORT[k]:8s} {grow:14s} {' · '.join(ev)}")
    return "\n".join(out)


def bars(h: dict, b0: int, b1: int, cuts: dict | None = None) -> str:
    sc, out = h["sc"], ["attacks on each 16th: # strong  + clear  . weak"]
    for b in range(b0, min(b1, len(h["edges"]) - 1) + 1):
        top = ranked(h, b)[:3]
        lead = top[0][0]
        out.append(f"── {b} · {SS._mmss(SS.bar_start(sc, b))} · " + ", ".join(
            f"{SS.SHORT[k]} {v - top[0][1]:+.0f}" + (f" ({c})" if (c := change(h, k, b)) else "") for k, v in top)
            + (f" · drums {c}" if (c := change(h, "drums", b)) else ""))
        cs = cells(h, lead, b)
        second = [k for k, v in top[1:] if v >= top[0][1] - 6]
        for k in [lead, *second, "drums"]:
            out.append(f"  {SS.SHORT[k]:7s}{row([mark(x) for x in cells(h, k, b)])}")
        if cuts is not None:
            hand = [cuts.get((b, i), "") for i in range(16)]
            out.append(f"  {'cuts':7s}{row([{'': ' ', 'L': 'L', 'R': 'R'}.get(x, 'B') for x in hand])}")
            miss = [f"{b}.{i // 4 + 1}.{i % 4}" for i in range(16) if cs[i] >= 0.45 and not hand[i]]
            if miss:
                out.append(f"  open   {len(miss)} of {sum(x >= 0.45 for x in cs)} clear {SS.SHORT[lead]} attacks: {' '.join(miss)}")
    return "\n".join(out)


def report(s, spec: str | None) -> str:
    """For a map session: s.meta names the song, s.map() holds the notes."""
    h = hear(s.meta["audio"])
    cuts: dict = {}
    for n in s.map().notes:
        rel = n["b"] - s.off
        i = round(rel * 4)
        if abs(rel * 4 - i) < 0.3:
            key = (i // 16 + 1, i % 16)
            cuts[key] = "".join(sorted(set(cuts.get(key, "") + "LR"[n["c"]])))
    if spec:
        return bars(h, *s.bar_range(spec), cuts)
    out = [journey(h), "", "bars where the leader's clear attacks are mostly unplayed (a choice, or an instrument you missed?):"]
    for b in range(1, len(h["edges"])):
        lead = ranked(h, b)[0][0]
        hit = [i for i, x in enumerate(cells(h, lead, b)) if x >= 0.45]
        got = sum((b, i) in cuts for i in hit)
        if len(hit) >= 6 and got < 0.6 * len(hit):
            out.append(f"  {b:3d} {SS._mmss(SS.bar_start(h['sc'], b))} {SS.SHORT[lead]}: {got} of {len(hit)}")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song")
    ap.add_argument("--bars")
    a = ap.parse_args(argv)
    h = hear(a.song)
    print(bars(h, *SS._range(a.bars)) if a.bars else journey(h))
    return 0


if __name__ == "__main__":
    sys.exit(main())
