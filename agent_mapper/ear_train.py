#!/usr/bin/env python
"""EAR TRAIN: teach the judge in `sounds.py` which jumps are real sounds, on made-up songs with known answers.

    python agent_mapper/ear_train.py            # trains on the `wild` songs, tests on unheard instruments and the four arranged songs

It sees numbers that describe a jump, never the name of a source or an instrument. Test songs use programs that training never had.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ear_score as ES  # noqa: E402
import sounds as S  # noqa: E402

FLOOR = .3


def examples(song: str, ideal: bool) -> tuple[np.ndarray, np.ndarray, dict]:
    """Every jump in every source of a song, and whether a known part really starts a sound there that lives in this source."""
    solos, tr = ES.stems(song, True), ES.truth(song)
    st = solos if ideal else ES.stems(song, False)
    E, hz = S.spectra(st)
    N, around = S.shares(E)
    R = {k: S.rise(N[k], around) for k in E}
    mr = S.mix_rise(E)
    T, _ = S.spectra(solos)
    on = {p: ES.onsets(v["notes"]) for p, v in tr["parts"].items()}
    n = min(x.shape[1] for x in (*E.values(), *T.values()))
    X, y, info = [], [], []
    for k in E:
        ev = [e for e in S.starts(R[k], FLOOR) if e[1] < n - 12]
        if not ev:
            continue
        X.append(S.features(k, ev, N, R, E, hz, mr))
        for a, p in ev:
            t, good = a / S.FPS, None
            here = E[k][:, p:p + 10].mean(1)
            for part, o in on.items():
                if len(o) and np.abs(o - t).min() < .05:
                    sp = T[part][:, p:p + 10].mean(1)
                    mine = np.minimum(here, sp).sum() / (here.sum() + 1e-12)
                    most = max(np.minimum(E[u][:, p:p + 10].mean(1), sp).sum() for u in E)
                    if mine > .4 and np.minimum(here, sp).sum() > .3 * most:
                        good = part
            y.append(good is not None)
            info.append((song, k, t, good))
    return np.concatenate(X), np.array(y), info


def main() -> None:
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.neural_network import MLPClassifier
    have = sorted(p.stem for p in (ES.D / "stems").glob("*.npz"))
    train = sorted(p.stem for p in (ES.D / "truth").glob("wild*.json") if "T" not in p.stem)
    tests = {"unheard instruments": [s for s in have if "T" in s], "arranged songs": [s for s in have if s in ES.SONGS]}
    print("training on", len(train), "songs,", sum(s in have for s in train), "of them separated")
    A = [examples(s, False)[:2] for s in train if s in have] + [examples(s, True)[:2] for s in train]
    X, y = np.concatenate([a[0] for a in A]), np.concatenate([a[1] for a in A])
    mean, std = X.mean(0), X.std(0) + 1e-6
    nets = [MLPClassifier((32, 16), alpha=1e-2, max_iter=150, early_stopping=True, random_state=r).fit((X - mean) / std, y) for r in range(3)]
    net = max(nets, key=lambda m: m.best_validation_score_)
    np.savez(HERE / "ear_judge.npz", mean=mean, std=std, layers=len(net.coefs_), **{f"w{i}": w.astype("float32") for i, w in enumerate(net.coefs_)},
             **{f"b{i}": b.astype("float32") for i, b in enumerate(net.intercepts_)})
    S._JUDGE.clear()
    print(f"{len(y)} jumps, {y.mean():.0%} real")
    for name, songs in tests.items():
        for s in songs:
            x, t, _ = examples(s, False)
            q = S.judge(x)
            print(f"  {name:20s} {s:12s} jumps {len(t):5d} real {t.mean():.0%}  rank quality {roc_auc_score(t, q):.3f} (size alone {roc_auc_score(t, x[:, 0]):.3f})"
                  f"  at 0.5: right {t[q >= .5].mean():.2f} found {(q[t] >= .5).mean():.2f}")
    print("what matters (rank quality lost when shuffled):", end=" ")
    rng, base = np.random.default_rng(0), roc_auc_score(y, S.judge(X))
    d = []
    for i in range(X.shape[1]):
        Z = X.copy()
        rng.shuffle(Z[:, i])
        d.append((base - roc_auc_score(y, S.judge(Z)), S.FEATS[i]))
    print(", ".join(f"{b} {a:.3f}" for a, b in sorted(d, reverse=True)[:8]))


if __name__ == "__main__":
    main()
