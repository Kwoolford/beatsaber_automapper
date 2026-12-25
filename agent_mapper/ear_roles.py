#!/usr/bin/env python
"""EAR ROLES: what makes good mappers follow a voice? Learned from human maps, so the role map does not rest on a guess.

    python agent_mapper/ear_roles.py [--diff ExpertPlus]        # prints what matters, tests on songs left out, writes ear_roles.json

For every section of every song: how well the rhythm of each voice explains the rhythm of the human cuts (correlation over 16ths),
against how that voice behaves there (`voices.CUES`). No voice or instrument names go in.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ear_follow as EF  # noqa: E402
import sounds as S  # noqa: E402
import voices as V  # noqa: E402


def rows(job) -> tuple[str, list]:
    song, spb, b = job
    H = S.find(EF.stems(song))
    g = V.Grid(np.arange(int(H["dur"] / spb) + 1) * spb)
    vs = V.split(H["sounds"])
    T = V.table(vs, H, g)
    secs = V.sections(T)
    C = V.cues(vs, T, g, secs)
    y = np.zeros(g.bars * 16 + 16)
    c = np.round(b * 4).astype(int)
    y[c[(c >= 0) & (c < len(y))]] = 1
    A = {}
    for v in T["names"]:
        a = np.zeros(len(y))
        for x in vs[v]:
            i = int(round(float(g.pos(x["t"] + .012)) * 4))
            if 0 <= i < len(a) and x["sure"] >= V.SURE and x["heard"] >= V.HEARD:
                a[i] = 1
        A[v] = a
    out = []
    for i, (p, q) in enumerate(secs):
        s = slice(p * 16, q * 16)
        if q - p < 2 or not .1 < y[s].mean() < .95:
            continue
        for j, v in enumerate(T["names"]):
            a = A[v][s]
            if a.sum() < 4:
                continue
            r = float(np.corrcoef(a, y[s])[0, 1]) if 0 < a.mean() < 1 else 0.0
            out.append((i, v, C[i, j].tolist(), r))
    return song, out


def main() -> None:
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold
    ap = argparse.ArgumentParser()
    ap.add_argument("--diff", default="ExpertPlus")
    a = ap.parse_args()
    h = EF.human(a.diff)
    jobs = [(k, v[0], v[1]) for k, v in sorted(h.items()) if (EF.STEMS / f"{k}.npz").exists()]
    with ProcessPoolExecutor(10) as ex:
        R = list(ex.map(rows, jobs))
    X = np.array([r[2] for _, o in R for r in o]); y = np.array([r[3] for _, o in R for r in o])
    grp = np.array([n for n, (_, o) in enumerate(R) for _ in o]); sec = np.array([n * 1000 + r[0] for n, (_, o) in enumerate(R) for r in o])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(6).split(Z, y, grp):
        pred[te] = RidgeCV(np.logspace(-1, 3, 9)).fit(Z[tr], y[tr]).predict(Z[te])
    def hit(score):
        """How much of the best possible choice of voice this way of choosing reaches, and how often it is the best."""
        got, top, ok = [], [], []
        for s in np.unique(sec):
            m = np.flatnonzero(sec == s)
            if len(m) > 1:
                k = m[np.argmax(score[m])]
                got.append(y[k]); top.append(y[m].max()); ok.append(y[k] >= y[m].max() - .03)
        return np.mean(got), np.mean(top), np.mean(ok)
    print(f"{len(R)} songs, {len(np.unique(sec))} sections, {len(y)} voices in sections")
    for name, sc in (("loudest (the old way)", X[:, 0]), ("strikes most", X[:, 1]), ("learned, songs left out", pred)):
        print(f"  choose by {name:26s} follows the human rhythm {hit(sc)[0]:.3f} of a possible {hit(sc)[1]:.3f}; the best voice {hit(sc)[2]:.0%} of the time")
    m = RidgeCV(np.logspace(-1, 3, 9)).fit(Z, y)
    print("weights:", ", ".join(f"{V.CUES[i]} {m.coef_[i]:+.3f}" for i in np.argsort(-np.abs(m.coef_))))
    (HERE / "ear_roles.json").write_text(json.dumps({"mean": mu.round(4).tolist(), "std": sd.round(4).tolist(), "w": m.coef_.round(4).tolist(), "b": round(float(m.intercept_), 4), "songs": len(R)}))


if __name__ == "__main__":
    main()
