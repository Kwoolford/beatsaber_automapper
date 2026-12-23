#!/usr/bin/env python
"""TEMPO MAP: follow a band that speeds up and slows down.

Most songs are made to a click and one tempo fits them. A live band wanders: September runs from 118 to 129 BPM, and a
fixed grid is a whole beat out before the end. Here the beat is followed through the drum hits, and the song gets a
second clock, the *straight* clock, on which every beat has the same length. The song score and the whole map session work
on the straight clock, so bars and sixteenths stay what they are; the map file carries the real tempo in `bpmEvents`.

    track(hits, grid, dur) -> (warp, bpm)       warp = [[real_s, straight_s], ...], a pair every 4 beats; [] = keep the fixed tempo
    to_straight(warp, t) / to_real(warp, t)                        between the clocks (numbers or arrays)
    bpm_events(warp, bpm)                                          v3 `bpmEvents` for the map file
"""
from __future__ import annotations

import numpy as np

STEP = .005                  # s, resolution of the beat search
WEIGHT = {"kick": 1.0, "snare": 1.3, "crash": 1.0, "hat": .25}
LOOSE, STIFF = 300.0, 4000.0  # how much a beat of the wrong length costs, first and second pass
GAIN = .25                   # how much better than the fixed grid the tracked one must explain the drums. Over 30 songs made
                             # to a click the gain was .13 at most (28 of them under .02); for September it was .62
VERSION = 1


def _envelope(hits, dur: float) -> np.ndarray:
    n = int(dur / STEP) + 2
    e = np.zeros(n)
    for h in hits:
        k = int(round(h[0] / STEP))
        if 0 <= k < n:
            e[k] = max(e[k], WEIGHT.get(h[1], .3))
    w = np.exp(-.5 * (np.arange(-8, 9) * STEP / .012) ** 2)
    return np.convolve(e, w, "same")


def _path(e: np.ndarray, per: np.ndarray, tight: float) -> np.ndarray:
    """Beats (steps) along the strongest path through `e` whose spacing stays near `per`, the beat length at each step."""
    mid = float(np.median(per))
    lag = np.arange(int(mid * .84), int(mid * 1.18) + 1)
    loglag = np.log(lag)
    n = len(e)
    best, back = e.copy(), np.full(n, -1)
    for i in range(lag[0], n):
        j = i - lag
        ok = j >= 0
        c = best[j[ok]] - tight * (loglag[ok] - np.log(per[i])) ** 2
        k = int(np.argmax(c))
        if c[k] > 0:
            best[i] = e[i] + c[k]
            back[i] = j[ok][k]
    tail = int(mid * 2)
    i = int(np.argmax(best[-tail:])) + n - tail
    out = []
    while i >= 0:
        out.append(i)
        i = back[i]
    return np.array(out[::-1])


def beats(hits, bpm: float, dur: float) -> np.ndarray:
    """Beat times. A loose pass learns how fast the band plays where; a stiff pass around that tempo then finds the beats,
    so it follows a drift but does not step onto the off-beat after a break."""
    e = _envelope(hits, dur)
    per = np.full(len(e), 60 / bpm / STEP)
    k = _path(e, per, LOOSE)
    gap = np.diff(k).astype(float)
    if len(gap) > 40:
        h = 16
        slow = np.array([np.median(gap[max(0, i - h):i + h + 1]) for i in range(len(gap))])
        mean = np.array([gap[max(0, i - h):i + h + 1][np.abs(gap[max(0, i - h):i + h + 1] / slow[i] - 1) < .05].mean() for i in range(len(gap))])
        per = np.interp(np.arange(len(e)), k[1:], mean)
        k = _path(e, per, STIFF)
    return k * STEP


def smooth(t: np.ndarray, half: int = 6) -> np.ndarray:
    """Each beat from a robust straight line through its neighbours: a drummer's jitter goes, the drift stays."""
    k = np.arange(len(t))
    out = np.empty(len(t))
    for i in k:
        a, b = max(0, i - half), min(len(t), i + half + 1)
        x, y = k[a:b] - i, t[a:b]
        w = np.ones(len(x))
        for _ in range(4):
            c = np.polyfit(x, y, 1, w=np.sqrt(w))
            r = np.abs(y - np.polyval(c, x))
            w = 1 / np.maximum(r, .008)
        out[i] = np.polyval(c, 0)
    return out


def order(hits, beat_of) -> float:
    """How well the kicks, snares and crashes sit on the eighths of a grid, 0 to 1. `beat_of` turns seconds into beats.
    On eighths a slip onto the off-beat changes nothing, so a tracker that slipped wins nothing by it."""
    t = np.array([h[0] for h in hits if h[1] in ("kick", "snare", "crash")])
    return float(abs(np.exp(4j * np.pi * beat_of(t)).mean())) if len(t) > 40 else 1.0


def track(hits, grid: dict, dur: float) -> tuple[list, float]:
    q = smooth(beats(hits, grid["bpm"], dur))
    k = np.arange(len(q))
    if len(q) < 64:
        return [], grid["bpm"]
    gain = order(hits, lambda t: np.interp(t, q, k)) - order(hits, lambda t: (t - grid["phase"]) / grid["spb"])
    if gain < GAIN:
        return [], grid["bpm"]
    bpm = round(float(60 * (len(q) - 1) / (q[-1] - q[0])), 2)           # the straight clock runs at the average tempo
    spb = 60 / bpm
    first = (q[4] - q[0]) / 4                                      # before the first drum: the opening tempo, from 0 to 0
    last = (q[-1] - q[-5]) / 4
    a = q[0] / first * spb
    pick = list(range(0, len(q), 4))
    warp = [[0.0, 0.0]] + [[float(q[i]), float(a + i * spb)] for i in pick]
    end = max(dur - q[pick[-1]], 1.0)
    warp.append([float(q[pick[-1]] + end), float(a + pick[-1] * spb + end / last * spb)])
    if q[0] < .02:
        warp.pop(1)
    return [[round(x, 5), round(y, 5)] for x, y in warp], bpm


def to_straight(warp, t):
    w = np.asarray(warp)
    return np.interp(t, w[:, 0], w[:, 1]) if len(w) else t


def to_real(warp, t):
    w = np.asarray(warp)
    return np.interp(t, w[:, 1], w[:, 0]) if len(w) else t


def bpm_events(warp, bpm: float) -> list[dict]:
    """The real tempo of each stretch, at its map beat: the game then plays every beat when the band does."""
    return [{"b": round(s0 * bpm / 60, 5), "m": round(bpm * (s1 - s0) / (r1 - r0), 5)} for (r0, s0), (r1, s1) in zip(warp, warp[1:])]


def beat_clock(events: list, bpm: float, grid: dict):
    """A published map's beats turned into the score's beats, through the recording's own time (its tempo events, our warp)."""
    warp = grid.get("warp") or []
    ev = sorted((e.get("b", 0.0), e["m"]) for e in events if e.get("m"))
    if not warp and len({m for _, m in ev}) < 2:
        k = grid["bpm"] / (ev[0][1] if ev else bpm)
        return lambda b: b * k
    if not ev or ev[0][0] > 0:
        ev.insert(0, (0.0, bpm))
    ev.append((ev[-1][0] + 4000.0, ev[-1][1]))
    at = [0.0]
    for (b0, m), (b1, _) in zip(ev, ev[1:]):
        at.append(at[-1] + (b1 - b0) * 60 / m)
    beat = [b for b, _ in ev]
    if warp:
        r0, s0, r1, s1 = *warp[-2], *warp[-1]
        warp = [*warp, [r1 + 9000, s1 + 9000 * (s1 - s0) / (r1 - r0)]]
    return lambda b: float(to_straight(warp, np.interp(b, beat, at))) / grid["spb"]


def retime(sc: dict, audio, cache) -> dict:
    """Put a song score on the straight clock when its band wanders; a song on a click comes back untouched.

    What is measured per bar (levels, energy, who is heard) is measured again on the real bars; that and the warp are cached
    in <song>.tempo.json. The stems' own events only change clock."""
    import json

    import leadline
    import songscore as SS
    from stemcache import SR, mix, stems_deformer
    f = cache / f"{sc['song']}.tempo.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    if d.get("version") != VERSION:
        warp, bpm = track(sc["stems"]["drums"]["hits"], sc["grid"], sc["dur"])
        d = {"version": VERSION, "warp": warp}
        if warp:
            st, m = stems_deformer(audio), mix(audio)
            n = min(len(m), *(len(v) for v in st.values()))
            m, st = m[:n], {k: v[:n] for k, v in st.items()}
            clock = lambda t: to_straight(warp, t)
            spb = 60 / bpm
            # which beat opens the bar: the one nearest the bar line the fixed fit found where the song starts
            g = {**sc["grid"], "bpm": bpm, "spb": spb, "bar_s": 4 * spb}
            beat0 = warp[1][1] % spb
            old = clock(max(sc["grid"]["phase"], 0.0))
            g["phase"] = beat0 + round((old - beat0) / spb) * spb
            g["phase"] += leadline.phase_fix(st["drums"], SR, g, clock)
            g["phase"] = round(g["phase"], 4)
            g["n_bars"] = int(np.ceil((warp[-1][1] - g["phase"]) / g["bar_s"]))
            r = np.diff([w[0] for w in warp[1:-1]])
            tempo = 60 * 4 / r
            g["source"] = (f"beat followed through the drums: the band plays {np.percentile(tempo, 2):.0f}-{np.percentile(tempo, 98):.0f} BPM, "
                           f"written as {bpm:.2f} on an even grid; the map file carries the real tempo; 4/4 assumed")
            real = [float(to_real(warp, g["phase"] + i * g["bar_s"])) for i in range(g["n_bars"] + 1)]
            d |= {"grid": g, **SS.bar_levels(st, m, real), "heard": leadline.heard(st, SR, g, clock)}
        f.write_text(json.dumps(d, separators=(",", ":")))
    if not d["warp"]:
        return sc
    w = d["warp"]
    old = sc["grid"]
    sc["grid"] = {**d["grid"], "warp": w}
    g = sc["grid"]
    for k in ("levels", "energy", "heard"):
        sc[k] = d[k]
    c = lambda t: round(float(to_straight(w, t)), 4)
    for st in sc["stems"].values():
        for ev in st.get("hits", []) + st.get("lead", []):
            ev[0] = c(ev[0])
        for ev in st.get("notes", []):
            ev[0], ev[1] = c(ev[0]), round(c(ev[0] + ev[1]) - c(ev[0]), 4)
    for x in sc["lyrics"]["words"]:
        x[0], x[1] = c(x[0]), c(x[1])
    at = sorted({round((to_straight(w, max(old["phase"] + (s["bar0"] - 1) * old["bar_s"], 0)) - g["phase"]) / g["bar_s"]) + 1 for s in sc["sections"]})
    at[0] = 1
    for i, s in enumerate(sc["sections"][:len(at)]):
        s["bar0"], s["bars"] = int(at[i]), int((at[i + 1] if i + 1 < len(at) else g["n_bars"] + 1) - at[i])
    first: dict = {}
    for s in sc["sections"]:
        s["repeat_of_bar"] = first.get(s["label"])
        first.setdefault(s["label"], s["bar0"])
    return sc
