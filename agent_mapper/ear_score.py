#!/usr/bin/env python
"""EAR SCORE: how well the listening finds sounds that are known (`ear_truth.py` songs), for every kind of part alike.

    python agent_mapper/ear_score.py             # separated audio and, as the ceiling, the untouched parts
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sounds as S  # noqa: E402

D = HERE.parents[0] / "outputs" / "ears"
SONGS = ("band", "electronic", "acoustic", "orchestral")


def match(true: np.ndarray, got: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Greedy one-to-one pairing in time: index of the found sound per true one, or -1; and the used mask."""
    used, idx = np.zeros(len(got), bool), np.full(len(true), -1)
    for i, t in enumerate(true):
        for j in np.argsort(np.abs(got - t))[:3]:
            if abs(got[j] - t) <= tol and not used[j]:
                used[j] = True
                idx[i] = j
                break
    return idx, used


def truth(song: str) -> dict:
    return json.loads((D / "truth" / f"{song}.json").read_text())


def stems(song: str, ideal: bool) -> dict[str, np.ndarray]:
    z = np.load(D / "truth" / f"{song}_solo.npz") if ideal else np.load(D / "stems" / f"{song}.npz")
    return {k: z[k].astype("float32") for k in z.files if not k.startswith("rms")}


def onsets(notes) -> np.ndarray:
    t = np.array(sorted(n[0] for n in notes))
    return t[np.concatenate([[True], np.diff(t) > .03])]


def old(y: np.ndarray, cut: float = .45) -> np.ndarray:
    """What `focus.py` called a clear strike."""
    import focus as F
    f = F.flux(y, S.SR)
    pk = np.array([i for i in range(2, len(f) - 2) if f[i] == f[i - 2:i + 3].max() and f[i] > .5])
    if not len(pk):
        return np.array([])
    ref = np.percentile(f[pk], 85)
    return pk[f[pk] >= cut * ref] * F.HOP / S.SR


def main(floors=(1.0, 1.5, 2.0, 3.0), tol=.05) -> None:
    for ideal in (True, False):
        print("\n== the untouched parts (ceiling)" if ideal else "\n== separated from the mix (what the kit really gets)")
        print(f"{'song':11s}{'part':8s}{'true':>5s} {'source':12s}{'old hit/right':>15s}" + "".join(f"{'>=' + str(f) + '%':>12s}" for f in floors) + "   late ms")
        for song in SONGS:
            st, tr = stems(song, ideal), truth(song)
            H = S.find(st)["sounds"]
            by = {k: np.array([x["t"] for x in H if x["src"] == k]) for k in st}
            hv = {k: np.array([x["heard"] * (x["sure"] >= .5) for x in H if x["src"] == k]) for k in st}
            for part, v in tr["parts"].items():
                T = onsets(v["notes"])
                def f1(g):
                    if not len(g):
                        return 0, 0, 0, 0
                    i, u = match(T, g, tol)
                    r, p = (i >= 0).mean(), u.mean()
                    late = np.median((g[i[i >= 0]] - T[i >= 0]) * 1000) if (i >= 0).any() else 0
                    return 2 * r * p / max(r + p, 1e-9), r, p, late
                src = part if ideal else max(st, key=lambda k: f1(by[k][hv[k] >= 1.0])[0] if len(by[k]) else 0)
                o = f1(old(st[src]))
                row = [f1(by[src][hv[src] >= f]) for f in floors]
                print(f"{song:11s}{part:8s}{len(T):5d} {src:12s}{o[1]:8.2f}/{o[2]:.2f}  " + "".join(f"{r[1]:7.2f}/{r[2]:.2f}" for r in row) + f"{row[0][3]:+8.0f}")


def meaning() -> None:
    """Section borders and the lead, on the four arranged songs, from separated audio."""
    import voices as V
    import hear as HE
    right = every = 0
    for song in SONGS:
        st, tr = stems(song, False), truth(song)
        raw = S.find(st)
        h = HE.build({**raw, "level": {k: v[::8] for k, v in raw["level"].items()}}, V.Grid(tr["beats"]))
        found = [a + 1 for a, _ in h["sections"]]
        want = [x["bars"][0] + 1 for x in tr["sections"]]
        print(f"\n{song}: borders true {want} found {found}")
        E, _ = S.spectra(st)
        P, _ = S.spectra(stems(song, True))
        for sec in tr["sections"]:
            a, b = sec["bars"]
            lead = next(k for k, r in sec["roles"].items() if r == "lead")
            C = V.cues(h["voices"], h["table"], h["grid"], [(a, b)])
            r = V.roles(h["voices"], h["table"], h["grid"], [(a, b)], C)[0]
            got = next((v for v in h["table"]["names"] if r[v]["role"] == "lead"), None)
            i, j = int(h["grid"].time(a + 1) * S.FPS), int(h["grid"].time(b + 1) * S.FPS)
            src = h["voices"][got][0]["src"] if got else None
            home = max(E, key=lambda k: np.minimum(E[k][:, i:j], P[lead][:, i:j]).sum())
            ok = src == home
            right, every = right + ok, every + 1
            print(f"  {a + 1:2d}-{b:<2d} lead is {lead:8s} (lives in {home}), found {got}  {'ok' if ok else 'WRONG'}")
    print(f"lead right in {right} of {every} sections")


if __name__ == "__main__":
    meaning() if sys.argv[1:] == ["roles"] else main()
