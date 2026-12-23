"""HAND GRID — put a song on the beat you would tap, when the tempo fit read half, double or the wrong beat.

    songscore.py SONG --grid try            candidates: tempo, where the beat falls, what share of kicks and snares land on it
    songscore.py SONG --grid 171@0.35       use 171 BPM with a downbeat (x.1.0) near 0.35 s; the drums fine-tune it
    songscore.py SONG --grid auto           back to the fitted grid

Do it before `session.py new`: a session keeps the grid it was made on. The choice is cached in <song>.hand.json beside the score.
A song whose tempo is followed bar by bar (tempomap.py) is refused: one constant tempo would undo that work."""
from __future__ import annotations

import json
import math

import numpy as np

HAND_VERSION = 1


def _hits(sc: dict) -> np.ndarray:
    return np.array([h[0] for h in sc["stems"].get("drums", {}).get("hits", []) if h[1] in ("kick", "snare")])


def candidates(sc: dict) -> list[dict]:
    """For each simple multiple of the fitted tempo, the 16th that holds most kicks and snares, best share first."""
    g, t, out = sc["grid"], _hits(sc), []
    if len(t) < 20:
        return out
    slot = g["spb"] / 4                                       # the detector stamps hits up to 25 ms early, the same all song: take that out
    early = float(np.angle(np.exp(2j * np.pi * (t - g["phase"]) / slot).mean()) / (2 * np.pi) * slot)
    for k, name in ((.5, "half"), (2 / 3, "2/3"), (1, "as fitted"), (4 / 3, "4/3"), (1.5, "3/2"), (2, "double")):
        bpm = g["bpm"] * k
        if not 60 <= bpm <= 260:
            continue
        spb = 60 / bpm
        x = (t - early - g["phase"]) / (spb / 4)
        cell, near = np.round(x).astype(int) % 4, np.abs((x + .5) % 1 - .5) < .25        # near: hits that keep to the 16ths at all
        share = [float(np.mean((cell == i) & near)) for i in range(4)]
        i = int(np.argmax(share))
        out.append({"name": name, "bpm": round(bpm, 2), "at": round((g["phase"] + i * spb / 4) % spb, 3), "on_beat": share[i], "on_16ths": float(near.mean())})
    return sorted(out, key=lambda c: -c["on_beat"])


def try_text(sc: dict) -> str:
    c = candidates(sc)
    if not c:
        return "# too few kicks and snares to compare tempos: tap it yourself and give --grid BPM@SECONDS"
    L = [f"# now: {sc['grid']['bpm']:.2f} BPM, bar 1 at {sc['grid']['phase']:.3f} s. A high share is a hint, not an answer: a slow tempo with sparse",
         "# drums and a fast one with a kick on every beat both score well. Which would you tap, and where do the words and the bass start their bars?"]
    L += [f"{x['name']:>10}  {x['bpm']:7.2f} BPM   beat at {x['at']:.3f} s (+ any whole beat)   kicks and snares on the beat {x['on_beat']:.0%}, on its 16ths {x['on_16ths']:.0%}" for x in c]
    return "\n".join(L + ["# choose: --grid BPM@SECONDS, SECONDS = the time of any downbeat (x.1.0)"])


def parse(spec: str) -> tuple[float, float]:
    try:
        bpm, at = (float(x) for x in spec.split("@"))
    except ValueError:
        raise SystemExit("--grid wants try, auto or BPM@SECONDS, e.g. 171@0.35") from None
    if not (40 <= bpm <= 300 and at >= 0 and math.isfinite(at)):
        raise SystemExit(f"--grid {spec}: BPM must be 40-300 and the downbeat a time in the song")
    return bpm, at


def make(sc: dict, bpm: float, at: float, dur: float) -> dict:
    """The new grid: bar 1 is the downbeat nearest the start of the song."""
    spb = 60 / bpm
    bar = 4 * spb
    phase = at % bar
    if phase > bar - spb / 4:                              # a hair before the first sample is still bar 1
        phase -= bar
    return {**sc["grid"], "bpm": round(bpm, 3), "spb": spb, "bar_s": bar, "phase": phase, "n_bars": int(math.ceil((dur - phase) / bar)),
            "source": f"set by hand: {bpm:g} BPM, a downbeat at {at:g} s; 4/4 assumed; no tempo changes tracked"}


def apply(sc: dict, d: dict) -> dict:
    """The score on the hand grid. Events keep their times; what is counted per bar was measured again."""
    old, g = sc["grid"], dict(d["grid"])
    sc["grid"] = g
    for k in ("levels", "energy", "heard"):
        sc[k] = d[k]
    at = sorted({min(max(round((old["phase"] + (s["bar0"] - 1) * old["bar_s"] - g["phase"]) / g["bar_s"]) + 1, 1), g["n_bars"]) for s in sc["sections"]})
    secs = []
    for i, b in enumerate(at):
        t = g["phase"] + (b - 1) * g["bar_s"]
        src = max((s for s in sc["sections"] if s["t0"] <= t + g["bar_s"]), key=lambda s: s["t0"], default=sc["sections"][0])
        b = 1 if i == 0 else b
        secs.append({**src, "bar0": b, "bars": (at[i + 1] if i + 1 < len(at) else g["n_bars"] + 1) - b})
    first: dict = {}
    for s in secs:
        s["repeat_of_bar"] = first.get(s["label"])
        first.setdefault(s["label"], s["bar0"])
    sc["sections"] = secs
    return sc


def read(song: str, cache) -> dict | None:
    f = cache / f"{song}.hand.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    return d if d.get("version") == HAND_VERSION else None


def choose(sc: dict, audio, cache, spec: str) -> str:
    """Measure the bars again on the chosen grid and keep the choice."""
    f = cache / f"{sc['song']}.hand.json"
    if spec == "auto":
        had = f.exists()
        f.unlink(missing_ok=True)
        return "# back to the fitted grid" if had else "# the fitted grid was in use already"
    if sc["grid"].get("warp"):
        raise SystemExit("this song's tempo is followed bar by bar; a constant tempo would undo that")
    import leadline
    import songscore as SS
    from stemcache import SR, mix, stems_deformer
    bpm, at = parse(spec)
    if at > sc["dur"]:
        raise SystemExit(f"--grid {spec}: the song is {sc['dur']:.0f} s long")
    st, m = stems_deformer(audio), mix(audio)
    n = min(len(m), *(len(v) for v in st.values()))
    m, st = m[:n], {k: v[:n] for k, v in st.items()}
    g = make(sc, bpm, at, n / SR)
    fix = leadline.phase_fix(st["drums"], SR, g)
    g = {**g, "phase": round(g["phase"] + fix, 4)}
    d = {"version": HAND_VERSION, "grid": g, **SS.bar_levels(st, m, [g["phase"] + i * g["bar_s"] for i in range(g["n_bars"] + 1)]),
         "heard": leadline.heard(st, SR, g)}
    f.write_text(json.dumps(d, separators=(",", ":")))
    old = [p.name for p in (cache.parent / "sessions").glob("*") if (p / "history.jsonl").exists() and sc["song"] in p.name]
    return (f"# grid set: {g['bpm']} BPM, bar 1 at {g['phase']:.3f} s ({fix * 1000:+.0f} ms from the drums), {g['n_bars']} bars"
            + (f"\n# made on the old grid, so their addresses no longer match this score: {', '.join(old)}" if old else ""))
