#!/usr/bin/env python
"""SOUNDS: every sound of a song as one record, the same fields for any instrument (docs/AUDIO_UPGRADE_PLAN.md, level 1).

Rule of this file: nothing here may know what instrument it is looking at. A source is just a track that a separator produced.

The one unit is `heard`: at the moment a sound starts, how much of everything a listener hears changes because of it, in percent.
Each source gets only its share of every pitch band (what louder sources cover, it does not get), loudness is compressed the way
hearing compresses it, and the jump is divided by the loudness of the whole song around it. So a copy of the drums inside a quiet
source, or a string that rings on, comes out small without any special case, and a kick and a flute can be compared.
"""
from __future__ import annotations

import numpy as np

SR, HOP, NFFT, MELS = 22050, 128, 1024, 72
FPS = SR / HOP
LOOK = 5            # frames looked back for "how loud was it just before" (29 ms)
GAP = int(.045 * FPS)     # two starts of one source closer than this are one sound


def _weights(freqs: np.ndarray) -> np.ndarray:
    """A-weighting as a power factor: how much a listener gets of each band."""
    f2 = np.maximum(freqs, 10.0) ** 2
    ra = 12194 ** 2 * f2 ** 2 / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194 ** 2))
    return (1.2589 * ra) ** 2


def spectra(stems: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Power per source on a mel scale, hearing-weighted: {name: [bands, frames]}, and the band centres in Hz."""
    import librosa
    fb = librosa.filters.mel(sr=SR, n_fft=NFFT, n_mels=MELS, fmin=35, fmax=10500)
    hz = librosa.mel_frequencies(MELS + 2, fmin=35, fmax=10500)[1:-1]
    w = _weights(hz)[:, None]
    n = min(len(y) for y in stems.values())
    return {k: (fb @ (np.abs(librosa.stft(np.asarray(y[:n], np.float32), n_fft=NFFT, hop_length=HOP)) ** 2) * w).astype(np.float32)
            for k, y in stems.items()}, hz


def shares(E: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """What a listener gets of each source per band and frame, and the loudness of everything around each frame."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    tot = sum(E.values())
    top = float(np.percentile(tot, 99.9)) + 1e-12
    tot = tot + top * 1e-6                       # 60 dB under the peak nobody hears it
    N = {k: (e / tot) * (tot / top) ** .3 for k, e in E.items()}
    allofit = ((tot / top) ** .3).sum(0) - MELS * (1e-6 ** .3)
    around = uniform_filter1d(maximum_filter1d(allofit, int(.4 * FPS)), int(.8 * FPS))
    return N, np.maximum(around, .12 * np.percentile(around, 95))


def rise(N: np.ndarray, around: np.ndarray) -> np.ndarray:
    """[bands, frames] of what is new against the loudest it was in the last 12-30 ms, in percent of all that is heard."""
    from scipy.ndimage import maximum_filter1d
    before = maximum_filter1d(N, LOOK, axis=1, origin=LOOK // 2)       # max over [t-LOOK+1, t]
    before = np.pad(before, ((0, 0), (3, 0)))[:, :-3]
    return 100 * np.maximum(N - before, 0) / around


def starts(R: np.ndarray, floor: float) -> list[tuple[int, int]]:
    """(start, peak) frames of the jumps in one source."""
    from scipy.ndimage import maximum_filter1d
    r = R.sum(0)
    r = np.convolve(r, [.25, .5, .25], "same")
    pk = np.flatnonzero((r == maximum_filter1d(r, 2 * GAP + 1)) & (r >= floor))
    out = []
    for p in pk:
        a = p
        while a > 0 and p - a < 12 and r[a - 1] < r[a] and r[a - 1] > .3 * r[p]:
            a -= 1
        out.append((a, int(p)))
    return out


def pitch(before: np.ndarray, after: np.ndarray, midi: np.ndarray) -> tuple[float | None, float]:
    """Strongest pitch of what is new, by adding up harmonics. (midi, how clear 0-1)"""
    d = np.maximum(np.sqrt(after) - np.sqrt(before), 0)
    if d.sum() <= 0:
        return None, 0.0
    per = 3                                      # bins a semitone
    h = d.copy()
    for semi, w in ((12, .7), (19, .5), (24, .4), (28, .3), (31, .2)):
        s = semi * per
        h[:-s] += w * d[s:]
    below = np.zeros_like(h)                     # an octave below that is itself present explains this one
    below[12 * per:] = d[:-12 * per]
    h = h * (d > .15 * d.max()) - .3 * below
    i = int(np.argmax(h))
    near = d[max(0, i - 1):i + 2].sum()
    return float(midi[i]), float(min(1.0, 3 * near / d.sum()))


FEATS = ("size", "above its surroundings", "dip before", "dip after", "louder than the last 0.35 s", "louder than just before", "bands", "brightness",
         "attack", "share of the mix", "jump of the mix", "likeness to another source", "size against that source", "likeness to what already sounded",
         "treble", "had faded", "against its big neighbours")


def features(k: str, ev: list, N: dict, R: dict, E: dict, hz: np.ndarray, mixrise: np.ndarray) -> np.ndarray:
    """What the judge sees of each jump. Nothing says which source or instrument it is."""
    from scipy.ndimage import median_filter
    r, lvl = R[k].sum(0), N[k].sum(0)
    r = np.convolve(r, [.25, .5, .25], "same")
    med = median_filter(r, int(1.4 * FPS)) + .02
    tot = sum(E.values()) + 1e-12
    treble = hz > 3000
    others = [u for u in N if u != k]
    big = np.array([r[p] for _, p in ev])
    tp = np.array([p for _, p in ev])
    out = []
    for j, (a, p) in enumerate(ev):
        d = R[k][:, max(p - 1, 0):p + 2].mean(1) + 1e-9
        q = d / d.sum()
        w = lambda x, lo, hi: x[max(p + lo, 0):max(p + hi, 1)]
        was = w(lvl, -60, -4)
        was = was if len(was) else np.zeros(1)
        now = w(lvl, 0, 8).max() + 1e-6
        just = w(lvl, -10, -4).mean() if p > 4 else 0.0
        pre = N[k][:, max(p - 8, 0):max(p - 3, 1)].mean(1)
        best, ratio = 0.0, 0.0
        for u in others:
            du = R[u][:, max(p - 4, 0):p + 5].max(1)
            c = float(q @ du) / (np.linalg.norm(q) * np.linalg.norm(du) + 1e-9) if du.sum() > .3 * d.sum() else 0.0
            if c > best:
                best, ratio = c, np.log(du.sum() / d.sum() + 1e-6)
        near = big[(np.abs(tp - p) < 1.5 * FPS)]
        out.append([np.log(r[p] + .05), np.log(r[p] / med[p]), w(r, -12, -2).min() / r[p] if p > 2 else 0, w(r, 3, 15).min() / r[p] if p + 4 < len(r) else 0,
                    np.log(now / (was.max() + .02 * now)), np.log(now / (just + .02 * now)), float(np.exp(-(q * np.log(q)).sum())) / len(q), float((q * np.log(hz)).sum()) / 9,
                    (p - a) / 10, float((q * (E[k][:, p] / tot[:, p])).sum()), np.log((mixrise[max(p - 3, 0):p + 4].max() + .05) / (r[p] + .05)), best, ratio,
                    float(q @ pre) / (np.linalg.norm(q) * np.linalg.norm(pre) + 1e-9), float(q[treble].sum()), np.log((just + .02 * now) / (was.max() + .02 * now)),
                    np.log(r[p] / (np.percentile(near, 85) + 1e-6))])
    return np.nan_to_num(np.array(out, np.float32).reshape(-1, len(FEATS)))


def mix_rise(E: dict) -> np.ndarray:
    """The same jump measured on everything together: what a listener without separated tracks can notice."""
    N, around = shares({"all": sum(E.values())})
    r = rise(N["all"], around).sum(0)
    return np.convolve(r, [.25, .5, .25], "same")


def tone(col: np.ndarray) -> float:
    """0-1: does it ring at definite pitches (one or many), or is it a thud or a hiss? Peaks against the bed they stand on."""
    from scipy.ndimage import median_filter
    a = np.sqrt(np.maximum(col, 0))
    if a.max() <= 0:
        return 0.0
    bed = median_filter(a, 13)                   # 4 semitones: a chord's tones stand out of it, a broad thump does not
    return float(np.maximum(a - 1.5 * bed, 0).sum() / (a.sum() + 1e-9))


_JUDGE: dict = {}


def judge(X: np.ndarray) -> np.ndarray:
    """How likely each jump is a sound that really starts here, 0-1. A small net trained by `ear_train.py` on made-up songs."""
    import pathlib
    if not _JUDGE:
        # not in the repository: make it with ear_truth.py wild 9 4, separate those songs, ear_train.py (docs/TOOLKIT.md)
        _JUDGE.update(np.load(pathlib.Path(__file__).with_name("ear_judge.npz")))
    m = _JUDGE
    h = (X - m["mean"]) / m["std"]
    for i in range(int(m["layers"]) - 1):
        h = np.maximum(h @ m[f"w{i}"] + m[f"b{i}"], 0)
    i = int(m["layers"]) - 1
    return 1 / (1 + np.exp(-(h @ m[f"w{i}"] + m[f"b{i}"]).ravel()))


def find(stems: dict[str, np.ndarray], floor: float = .4) -> dict:
    """All sounds of a song. `floor`: percent of what is heard under which a jump is not even written down."""
    import librosa
    E, hz = spectra(stems)
    N, around = shares(E)
    names = list(E)
    R = {k: rise(N[k], around) for k in names}
    fmin, per = 32.7, 3
    midi = librosa.hz_to_midi(fmin) + np.arange(88 * per) / per
    out = []
    import pathlib
    judged = pathlib.Path(__file__).with_name("ear_judge.npz").exists()
    if not judged:
        import sys
        print("no ear_judge.npz: every jump counts as a sound, expect false ones (docs/TOOLKIT.md, 'Train the ears')", file=sys.stderr)
    mixed = mix_rise(E)
    for k in names:
        ev = starts(R[k], floor)
        if not ev:
            continue
        import librosa as L
        n = len(stems[k])
        C = np.abs(L.cqt(np.asarray(stems[k], np.float32), sr=SR, hop_length=512, fmin=fmin, n_bins=88 * per, bins_per_octave=12 * per, filter_scale=.6)) ** 2
        tail = N[k]
        sure = judge(features(k, ev, N, R, E, hz, mixed)) if judged else np.ones(len(ev))
        for j, (a, p) in enumerate(ev):
            d = R[k][:, max(p - 1, 0):p + 2].mean(1)
            s = float(d.sum())
            if s <= 0:
                continue
            q = d / s
            # its own colour, not what is left of it under louder sources: else one voice looks like two where another masks it
            mine = np.maximum(np.sqrt(E[k][:, p:p + 6].mean(1)) - np.sqrt(E[k][:, max(a - 4, 0):max(a - 1, 1)].mean(1)), 0) + 1e-12
            mine = mine / mine.sum()
            # rings: until it is 11 dB down, or a sure sound follows
            end = next((ev[z][0] for z in range(j + 1, len(ev)) if sure[z] >= .5), tail.shape[1] - 1)
            band = q > .3 * q.max()
            own = E[k][band, max(0, a - 6):min(end, p + int(8 * FPS)) + 1].sum(0)      # its own sound, whatever covers it
            own = np.convolve(own, np.ones(9) / 9, "same")                             # 50 ms: a rough tone is still one tone
            at = p - max(0, a - 6)
            lv = own[at:]
            gone = np.flatnonzero(lv < .08 * lv[:12].max()) if len(lv) else []         # 11 dB down
            stop = p + (int(gone[0]) if len(gone) else max(len(lv) - 1, 1))
            c0, c1 = int(a * HOP / 512), int(p * HOP / 512)
            m, clear = pitch(C[:, max(c0 - 2, 0):c0].mean(1) if c0 else C[:, 0] * 0, C[:, c1 + 1:c1 + 4].mean(1) if c1 + 4 < C.shape[1] else C[:, -1], midi)
            ton = tone(C[:, min(c1 + 2, C.shape[1] - 1):c1 + 7].mean(1)) if c1 + 3 < C.shape[1] else 0.0
            # is it a copy? the same new sound, at the same moment, much bigger in another source
            copy = None
            for u in names:
                if u != k:
                    du = R[u][:, max(p - 4, 0):p + 5].max(1)
                    if du.sum() > 4 * s and float(q @ du) / (np.linalg.norm(q) * np.linalg.norm(du) + 1e-9) > .85:
                        copy = u
            out.append({"t": round(a / FPS, 4), "src": k, "heard": round(s, 2), "sure": round(float(sure[j]), 2), "len": round((stop - a) / FPS, 3), "rings": len(gone) == 0,
                        "pitch": m, "clear": round(clear, 2), "tone": round(ton, 2), "bright": int(np.exp((mine * np.log(hz)).sum())),
                        "noisy": round(float(np.exp(-(mine * np.log(mine)).sum()) / len(mine)), 2), "copy": copy})
    out.sort(key=lambda x: x["t"])
    for i, x in enumerate(out):
        x["id"] = i
    lv = {k: 100 * N[k].sum(0) / around for k in names}
    return {"sounds": out, "level": lv, "around": around, "dur": len(around) / FPS}
