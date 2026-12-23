#!/usr/bin/env python
"""LEAD LINE — the notes the transcriber dropped, read straight from each stem.

basic-pitch loses fast runs: SO TIRED ROCK bar 8 is a guitar shred, solo and loud for the whole bar, and the
transcription stopped after beat 2. The mapper read the empty cells as silence and left the best moment of the
song unmapped (Kyle, 2026-12-21). So every pitched stem gets a second, simpler reading here: attacks from
spectral flux with a short window, and one pitch per attack (harmonic sum over a constant-Q transform).
It is monophonic and rougher than basic-pitch on chords, so it only FILLS: an attack is kept when no
transcribed note starts within 45 ms and the stem is within 15 dB of the mix there.

    leadline.fill(...) -> {phase_fix: s, fill: {stem: [[t, midi, strength], ...]}}     cached: outputs/songscore_cache/<song>.lead.json
"""
from __future__ import annotations

import json

import numpy as np

HOP = 128
LEAD_VERSION = 5
FMIN_MIDI = 40            # E2
OCT = 5
BPO = 36


def _attacks(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Attack times and strengths (1 = the stem's own strong attacks). 46 ms window, 5.8 ms hop."""
    import librosa
    S = np.log1p(100 * np.abs(librosa.stft(y, n_fft=1024, hop_length=HOP)))
    S = S[4:]                                                        # below ~90 Hz is thump, not attack
    flux = np.concatenate([[0, 0], np.maximum(S[:, 2:] - S[:, :-2], 0).mean(0)])
    ref = np.percentile(flux, 98) + 1e-9
    i = librosa.util.peak_pick(flux / ref, pre_max=5, post_max=5, pre_avg=17, post_avg=17, delta=0.10, wait=7)
    return i * HOP / sr, flux[i] / ref


def _pitches(y: np.ndarray, sr: int, on: np.ndarray) -> list[int]:
    """The strongest harmonic-sum pitch between each attack and the next (at most 150 ms)."""
    import librosa
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=HOP, fmin=librosa.midi_to_hz(FMIN_MIDI), n_bins=(OCT + 1) * BPO,
                           bins_per_octave=BPO, filter_scale=0.6))
    n = OCT * BPO
    H = C[:n].copy()
    for h, w in ((2, .6), (3, .35)):
        k = int(round(BPO * np.log2(h)))
        m = min(n, C.shape[0] - k)
        H[:m] += w * C[k:k + m]
    out = []
    for j, t in enumerate(on):
        a = int((t + 0.015) * sr / HOP)
        end = min(on[j + 1] if j + 1 < len(on) else t + 0.15, t + 0.15)
        b = max(int(end * sr / HOP), a + 2)
        seg = H[:, a:b].mean(1) if a < H.shape[1] else np.zeros(n)
        i = int(seg.argmax())
        while i >= BPO and seg[max(i - BPO - 1, 0):i - BPO + 2].max() > 0.45 * seg[i]:      # an overtone won: take the octave below
            i -= BPO
        out.append(int(round(FMIN_MIDI + i * 12 / BPO)))
    return out


HUMAN_LAG = 0.0025       # top mappers' notes sit 2-5 ms after the drum attack (1f8d6 1f913 1f767 1f333, 2026-12-22)


def phase_fix(drums: np.ndarray, sr: int, grid: dict, clock=lambda t: t) -> float:
    """Seconds to add to the grid's phase so it sits where top mappers put it: on the drum attacks.

    brief.py's fit runs 16-30 ms early (it follows onset-strength peaks, which lead the attack), so every
    note was early by that much. Measured against the human maps of four songs; after the fix they agree
    within a few ms. Returns 0 when there are under 20 clear drum attacks or they do not agree (70 % within 12 ms)."""
    h = 32
    n = len(drums) // h
    e = np.convolve(np.sqrt((drums[:n * h] ** 2).reshape(n, h).mean(1)), np.ones(3) / 3, "same")
    top = np.percentile(e, 99.5)
    pre = np.array([e[max(i - 14, 0):max(i - 3, 1)].max() for i in range(n)])
    on = np.where((e > 0.15 * top) & (e > 4 * pre))[0]
    t = np.array([q for j, q in enumerate(on) if j == 0 or q - on[j - 1] > 30]) * h / sr
    if len(t) < 20:
        return 0.0
    t = clock(t)
    cell = grid["spb"] / 4
    r = (((t - grid["phase"]) / cell + .5) % 1 - .5) * cell
    fix = float(np.median(r))
    return round(fix + HUMAN_LAG, 4) if np.mean(np.abs(r - fix) < 0.012) > 0.7 else 0.0


def heard(st: dict, sr: int, grid: dict, clock=lambda t: t) -> dict[str, list]:
    """Per bar, each stem's A-weighted level (dB, 0 = the song's loudest stem-bar): how loud it SOUNDS.

    Plain RMS calls drums and bass the loudest in nearly every bar, which says nothing about who leads."""
    from scipy.signal import stft
    n = grid["n_bars"]
    out = {}
    for k, y in st.items():
        f, t, Z = stft(y, sr, nperseg=2048, noverlap=0)
        f2 = f ** 2
        ra = 12194 ** 2 * f2 ** 2 / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194 ** 2))
        pw = (np.abs(Z) ** 2 * (ra ** 2)[:, None]).sum(0)
        b = np.floor((clock(t) - grid["phase"]) / grid["bar_s"]).astype(int)
        out[k] = [float(10 * np.log10(pw[b == i].mean() + 1e-14)) if (b == i).any() else -140.0 for i in range(n)]
    top = max(map(max, out.values()))
    return {k: [round(max(v - top, -90), 1) for v in x] for k, x in out.items()}


def fill(sc: dict, audio, cache, force: bool = False) -> dict:
    f = cache / f"{sc['song']}.lead.json"
    if f.exists() and not force:
        d = json.loads(f.read_text())
        if d.get("version") == LEAD_VERSION:
            return d
    from concurrent.futures import ThreadPoolExecutor
    from stemcache import SR, mix, stems_deformer
    st, m = stems_deformer(audio), mix(audio)
    win = int(0.12 * SR)

    def db(y, t):
        a = int(t * SR)
        return 10 * np.log10(np.mean(y[a:a + win] ** 2) + 1e-12)

    def one(k):
        y = st[k]
        if k == "bass" or sorted(sc["levels"][k])[-3] < -20:         # bass wobble reads as attacks; or it never plays
            return k, []
        on, s = _attacks(y, SR)
        keep = [j for j, t in enumerate(on) if db(y, t) > db(m, t) - 15 and db(y, t) > -45]
        on, s = on[keep], s[keep]
        if not len(on):
            return k, []
        p = _pitches(y, SR, on)
        have = np.array([x[0] for x in sc["stems"][k]["notes"]] or [-9.0])
        return k, [[round(float(t), 3), p[j], round(float(min(s[j], 1.5)), 2)] for j, t in enumerate(on)
                   if np.abs(have - t).min() > 0.045]
    with ThreadPoolExecutor(6) as ex:
        out = dict(ex.map(one, [k for k, v in sc["stems"].items() if v["kind"] == "pitched"]))
    d = {"version": LEAD_VERSION, "phase_fix": phase_fix(st["drums"], SR, sc["grid"]), "heard": heard(st, SR, sc["grid"]), "fill": out}
    f.write_text(json.dumps(d, separators=(",", ":")))
    return d
