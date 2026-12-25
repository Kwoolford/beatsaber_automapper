#!/usr/bin/env python
"""EAR FOLLOW: do the sounds we call important match what the best human mappers chose to play?

    python agent_mapper/ear_follow.py [--diff ExpertPlus] [--songs 12]

Per song: rank quality (0.5 = coin flip, 1 = perfect) of telling 16ths that have a human cut from 16ths that have none,
by the old strike marks, by the jump of the plain mix, and by the new sounds. This tests the ears, never a map.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import sounds as S  # noqa: E402

STEMS = REPO / "outputs" / "stem_cache_deformer"


def human(diff: str) -> dict[str, tuple[float, np.ndarray, np.ndarray]]:
    """{song: (seconds a beat, swing beats, hand)}"""
    import strokes as ST
    by: dict = {}
    for r in ST.load(diff):
        by[r["id"]] = [60 / r["bpm"], [x["b"] for x in r["swings"]], [x["c"] for x in r["swings"]]]
    return {k: (v[0], np.array(v[1]), np.array(v[2])) for k, v in by.items()}


def stems(song: str) -> dict[str, np.ndarray]:
    z = np.load(STEMS / f"{song}.npz")
    return {k: z[k].astype("float32") for k in z.files if not k.startswith("rms")}


def one(job) -> tuple:
    import torch
    torch.set_num_threads(2)
    from sklearn.metrics import roc_auc_score
    import focus as F
    song, spb, b = job
    st = stems(song)
    H = S.find(st)
    n = int(H["dur"] / (spb / 4))
    lo, hi = max(int(b.min() * 4) - 8, 0), min(int(b.max() * 4) + 8, n)
    y = np.zeros(n, bool)
    c = np.round(b * 4).astype(int)
    y[c[(c >= 0) & (c < n)]] = True
    cell = lambda t: int(round(t / (spb / 4)))
    new, sure = np.zeros(n), np.zeros(n)
    for x in H["sounds"]:
        i = cell(x["t"] + .012)
        if 0 <= i < n:
            new[i] = max(new[i], x["heard"])
            sure[i] = max(sure[i], x["heard"] * x.get("sure", 1))
    olds = np.zeros(n)
    for k, v in st.items():
        f = F.flux(v, S.SR)
        pk = [i for i in range(2, len(f) - 2) if f[i] == f[i - 2:i + 3].max() and f[i] > .5]
        if pk:
            ref = np.percentile(f[pk], 85)
            for p in pk:
                i = cell(p * F.HOP / S.SR)
                if 0 <= i < n:
                    olds[i] = max(olds[i], f[p] / ref)
    import librosa
    m = librosa.onset.onset_strength(y=sum(st.values()), sr=S.SR, hop_length=S.HOP)
    mix = np.array([m[max(int((i * spb / 4 - .03) * S.FPS), 0):int((i * spb / 4 + .04) * S.FPS) + 1].max(initial=0) for i in range(n)])
    s = slice(lo, hi)
    return song, y[s].mean(), *(roc_auc_score(y[s], v[s]) for v in (olds, mix, new, sure))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diff", default="ExpertPlus")
    ap.add_argument("--songs", type=int, default=12)
    a = ap.parse_args()
    h = human(a.diff)
    jobs = [(k, v[0], v[1]) for k, v in sorted(h.items()) if (STEMS / f"{k}.npz").exists()]
    jobs = jobs[::max(1, len(jobs) // a.songs)][:a.songs]
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(one, jobs))
    print(f"{'song':12s}{'cut on':>7s}{'old marks':>11s}{'plain mix':>11s}{'new heard':>11s}{'new+judge':>11s}")
    for r in rows:
        print(f"{r[0]:12s}{r[1]:7.0%}" + "".join(f"{x:11.3f}" for x in r[2:]))
    print(f"{'median':19s}" + "".join(f"{np.median([r[i] for r in rows]):11.3f}" for i in range(2, 6)))


if __name__ == "__main__":
    main()
