#!/usr/bin/env python
"""VOICES: from single sounds to streams, sections and roles (docs/AUDIO_UPGRADE_PLAN.md, levels 2-4).

Rule of this file: nothing here may know what instrument it is looking at. Voices are split by how their sounds differ, sections by
where the set of voices changes, roles by how each voice behaves. The source name only helps to print a label.
"""
from __future__ import annotations

import numpy as np

SURE = .5          # a sound the judge believes in
HEARD = 2.0        # percent: under this a listener hardly notices it (see `hear.py`: shown, never counted)


TONE = .08         # over this a sound rings at pitches; thuds and hisses measure 0-.02 (`sounds.tone`)


SOUNDS_ON, ON_TOP, TUNE = .3, .1, .4   # for the lead, among tones: sounding on, lying on top, moving like a tune. Middle of a flat stretch (17-18 of 20 known leads)


def split(sounds: list[dict]) -> dict[str, list[dict]]:
    """Voices: each source, divided where its sounds clearly fall into separate kinds (timbre and length, then register)."""
    from sklearn.mixture import GaussianMixture
    by: dict[str, list[dict]] = {}
    for x in sounds:
        by.setdefault(x["src"], []).append(x)
    out = {}
    for k, xs in by.items():
        good = [x for x in xs if x["sure"] >= SURE and x["heard"] >= HEARD and not x["copy"]]
        if len(good) < 8:
            continue
        # one row per sound. Units chosen so 1 is about "clearly different to a listener".
        F = lambda ys: np.array([[np.log2(y["bright"]) / .8, y["noisy"] / .2, np.log2(max(y["len"], .03)) / 2.0] for y in ys])
        X, lab, best = F(good), np.zeros(len(good), int), None
        for n in (2, 3, 4):
            if len(good) < 14 * n:
                break
            g = GaussianMixture(n, covariance_type="diag", reg_covar=.02, random_state=0, n_init=2).fit(X)
            q = g.predict(X)
            size = np.bincount(q, minlength=n)
            # apart: centres further from each other than the clouds are wide, in a direction a listener hears
            far = min(np.linalg.norm(g.means_[i] - g.means_[j]) / (np.sqrt(g.covariances_[i].mean()) + np.sqrt(g.covariances_[j].mean()) + 1e-6)
                      for i in range(n) for j in range(i))
            gap = min(np.linalg.norm(g.means_[i] - g.means_[j]) for i in range(n) for j in range(i))
            if size.min() >= max(6, .06 * len(good)) and far > 1.6 and gap > 1.2:
                best, lab = g, q
        order = {c: i for i, c in enumerate(sorted(set(lab), key=lambda c: X[lab == c][:, 0].mean()))}
        every = best.predict(F(xs)) if best is not None else np.zeros(len(xs), int)
        n = len(order)
        tag = {1: [""], 2: [" low", " high"], 3: [" low", " mid", " high"], 4: [" low", " lowmid", " highmid", " high"]}[max(n, 1)]
        for x, c in zip(xs, every):
            name = k + tag[order.get(c, 0)]
            x["voice"] = name
            out.setdefault(name, []).append(x)
    return out


class Grid:
    """Beats in seconds, wherever they come from. Four beats a bar unless told otherwise."""

    def __init__(self, beats: np.ndarray, per: int = 4):
        self.b, self.per = np.asarray(beats, float), per
        self.bars = (len(self.b) - 1) // per

    def pos(self, t):
        """Position in beats (fractional) of a time; continues past the ends."""
        i = np.arange(len(self.b))
        t = np.asarray(t, float)
        d0, d1 = self.b[1] - self.b[0], self.b[-1] - self.b[-2]
        return np.where(t < self.b[0], (t - self.b[0]) / d0, np.where(t > self.b[-1], i[-1] + (t - self.b[-1]) / d1, np.interp(t, self.b, i)))

    def time(self, bar: int) -> float:
        i = min(max((bar - 1) * self.per, 0), len(self.b) - 1)
        return float(self.b[i])


def table(voices: dict, H: dict, g: Grid) -> dict[str, np.ndarray]:
    """Per bar and voice: how much is heard of it (`have`), how much it strikes (`hit`), how often (`rate`)."""
    names = list(voices)
    have, hit, rate = (np.zeros((g.bars, len(names))) for _ in range(3))
    for j, v in enumerate(names):
        xs = voices[v]
        for x in xs:
            b = int(g.pos(x["t"] + .02) // g.per)
            if 0 <= b < g.bars and x["sure"] >= SURE:
                hit[b, j] += x["heard"]
                rate[b, j] += x["heard"] >= HEARD
        src = xs[0]["src"]
        lv = H["level"][src]
        fps = len(lv) / H["dur"]
        kin = [u for u in names if voices[u][0]["src"] == src]
        for b in range(g.bars):
            i, k = int(g.time(b + 1) * fps), int(g.time(b + 2) * fps)
            have[b, j] = float(lv[i:max(k, i + 1)].mean()) if i < len(lv) else 0.0
            if len(kin) > 1:                        # a shared source: divide its level by who strikes
                own = sum(x["heard"] for x in xs if g.time(b + 1) <= x["t"] + .02 < g.time(b + 2))
                every = sum(x["heard"] for u in kin for x in voices[u] if g.time(b + 1) <= x["t"] + .02 < g.time(b + 2))
                have[b, j] *= own / every if every else 1 / len(kin)
    return {"names": names, "have": have, "hit": hit, "rate": rate}


def sections(T: dict, cost: float = .25, least: int = 1, most: int = 16) -> list[tuple[int, int]]:
    """Bars grouped where the voices and what they do stay the same: the split with the smallest leftover change. [a, b) from 0."""
    X = np.concatenate([np.sqrt(T["have"]) / 3, np.log1p(T["hit"]) / 2, np.log2(1 + T["rate"]) / 2], 1)
    X = X[:, X.std(0) > 1e-6]
    n = len(X)
    c1, c2 = np.concatenate([[X[0] * 0], np.cumsum(X, 0)]), np.concatenate([[0], np.cumsum((X ** 2).sum(1))])
    dev = lambda a, b: c2[b] - c2[a] - ((c1[b] - c1[a]) ** 2).sum() / (b - a)
    step = np.median(((X[1:] - X[:-1]) ** 2).sum(1)) + 1e-6        # the usual change from bar to bar
    pen = cost * (4 * step + .02 * dev(0, n))
    best, prev = [0.0] + [np.inf] * n, [0] * (n + 1)
    for b in range(1, n + 1):
        for a in range(max(0, b - most), b - least + 1):
            v = best[a] + dev(a, b) + pen * (1.0 if (b - a) % 4 == 0 else 1.15)
            if v < best[b]:
                best[b], prev[b] = v, a
    out, b = [], n
    while b:
        out.append((prev[b], b))
        b = prev[b]
    return out[::-1]


CUES = ("presence", "strikes", "alone", "tuneful", "varied", "new", "special here", "rate", "held", "steady", "tone")


def cues(voices: dict, T: dict, g: Grid, secs: list[tuple[int, int]]) -> np.ndarray:
    """[section, voice, cue]: how each voice behaves in each section, on scales that mean the same for every voice."""
    names = T["names"]
    out = np.zeros((len(secs), len(names), len(CUES)))
    tot_have, tot_hit = T["have"].sum(1, keepdims=True) + 1e-6, T["hit"].sum(1, keepdims=True) + 1e-6
    share, hits = T["have"] / tot_have, T["hit"] / tot_hit
    pos = {v: [(float(g.pos(x["t"] + .012)), x) for x in voices[v] if x["sure"] >= SURE and x["heard"] >= HEARD] for v in names}
    for i, (a, b) in enumerate(secs):
        inside = {v: [(p, x) for p, x in pos[v] if a * g.per <= p < b * g.per] for v in names}
        cell = {v: {} for v in names}
        for v in names:
            for p, x in inside[v]:
                cell[v][round(p * 4)] = max(cell[v].get(round(p * 4), 0), x["heard"])
        beats = (b - a) * g.per
        for j, v in enumerate(names):
            xs = inside[v]
            c = out[i, j]
            c[0], c[1] = share[a:b, j].mean(), hits[a:b, j].mean()
            if a:
                c[5] = max(share[a:b, j].mean() - share[max(a - 4, 0):a, j].mean(), 0)
            c[6] = share[a:b, j].mean() / (share[:, j].mean() + .02)
            if not xs:
                continue
            c[2] = np.mean([h > 1.5 * max((cell[u].get(q, 0) for u in names if u != v), default=0) for q, h in cell[v].items()])
            m = [round(x["pitch"]) for _, x in xs if x["pitch"] is not None and x["tone"] > TONE]
            if len(m) >= 3:
                pr = np.unique(m, return_counts=True)[1] / len(m)
                c[3] = min(1.0, -(pr * np.log2(pr)).sum() / 3) * len(m) / len(xs)
            c[10] = np.median([x["tone"] for _, x in xs])
            c[7] = min(len(xs) / beats / 4, 1.0)
            gaps = np.diff([p for p, _ in xs])
            c[8] = min(1.0, np.mean([x["len"] for _, x in xs]) / 1.0)
            if len(gaps):
                c[9] = np.mean(np.abs(gaps - np.median(gaps)) < .1)
            rows = [frozenset(q - r * 16 for q in cell[v] if r * 16 <= q < r * 16 + 16) for r in range(a, b)]
            sim = [len(s & t) / max(len(s | t), 1) for s, t in zip(rows, rows[1:])]
            c[4] = 1 - np.mean(sim) if sim else .5
    return out


def habit(xs: list[dict], g: Grid) -> float:
    """How far behind (+) or ahead of the beat this voice usually plays, in beats: a player's feel or a slow attack, not an error."""
    q = np.array([float(g.pos(x["t"])) for x in xs if x["sure"] >= .8 and x["heard"] >= 2 * HEARD])
    if len(q) < 8:
        return -.024
    d = q * 2 - np.round(q * 2)
    d = d[np.abs(d) < .3] / 2
    return float(np.median(d)) if len(d) >= 8 else -.024


def rhythm(xs: list[dict], g: Grid, a: int, b: int) -> list[tuple[float, float, str]]:
    """How fast a voice plays, beat by beat, merged: [(from beat, to beat, "8ths")]. Beats from 0; only sounds a listener notices."""
    own = habit(xs, g)
    e = sorted((float(g.pos(x["t"])) - own, x["heard"]) for x in xs if x["sure"] >= SURE and x["heard"] >= HEARD)
    e = [x for x in e if a * g.per - .1 <= x[0] < b * g.per - .1]
    strong = np.percentile([x[1] for x in e], 80) if e else 0
    p = np.array([x[0] for x in e if x[1] >= .2 * strong])       # far under the voice's own strong strokes is detail, not its rhythm
    out: list = []
    fine = min(.045 / float(np.median(np.diff(g.b))), .1)        # 45 ms: under that a sound is not heard as off its place
    far = lambda h, n: np.abs(h * n - np.round(h * n)) / n
    for q in range(a * g.per, b * g.per):
        h = p[(p >= q - .1) & (p < q + .9)] - q
        if not len(h):
            w = "rest"
        else:
            n = next((n for n in (1, 2, 4) if far(h, n).max() <= fine), None)
            if len(h) >= 2 and far(h, 3).max() <= fine and (n is None or n == 4 and far(h, 3).max() < .5 * far(h, 4).max()):
                n = 3
            if n is None:
                n = 8 if len(h) > 4 or (far(h, 8).max() <= fine and np.diff(np.sort(h)).min(initial=1) < .2) else 0
            at = "+".join(("1", "e", "and", "a")[int(x) % 4] for x in sorted(set(np.round(h * 4).astype(int) % 4)))
            w = {1: "on the beat", 2: "8ths" if len(h) > 1 else "off the beat", 3: "triplets", 4: "16ths" if len(h) >= 4 else f"16ths with gaps ({at})", 8: "faster than 16ths", 0: "loose, between the grid"}[n]
        if out and out[-1][2] == w:
            out[-1][1] = q + 1
        else:
            out.append([q, q + 1, w])
    return [tuple(x) for x in out]


def sections_within(secs: list[tuple[int, int]], a: int, b: int) -> list[int]:
    return [x for x, _ in secs if a < x < b]


def follow(C: np.ndarray) -> np.ndarray:
    """How much good mappers follow a voice that behaves like this (`ear_roles.py`, learned from human maps)."""
    import json
    import pathlib
    m = json.loads(pathlib.Path(__file__).with_name("ear_roles.json").read_text())
    return ((C - np.array(m["mean"])) / np.array(m["std"])) @ np.array(m["w"]) + m["b"]


def roles(voices: dict, T: dict, g: Grid, secs: list[tuple[int, int]], C: np.ndarray) -> list[dict]:
    """One role per voice and section, with the reason. A line (it has tones) can lead; a pulse (thuds, hisses) drives, and leads
    only when no line is worth following."""
    names, out = T["names"], []
    F = follow(C)
    at = {v: {} for v in names}
    for v in names:
        for x in voices[v]:
            if x["sure"] >= SURE and x["heard"] >= HEARD:
                q = round(float(g.pos(x["t"] + .012)) * 4)
                at[v][q] = max(at[v].get(q, 0), x["heard"])
    for i, (a, b) in enumerate(secs):
        c, r = C[i], {}
        here = {v: {q: s for q, s in at[v].items() if a * 4 * g.per <= q < b * 4 * g.per} for v in names}
        w = np.array([sum(here[v].values()) for v in names])
        w = w / (w.sum() + 1e-6)
        live = [j for j in range(len(names)) if w[j] >= .04 or (c[j, 0] >= .12 and w[j] > 0)]
        line = lambda j: c[j, 10] >= TONE
        dup = {}
        for j in live:                                   # a copy: hardly ever strikes without a bigger voice that has the same rhythm
            for k in live:
                if k != j and w[k] > 1.6 * w[j] and len(here[names[j]]) >= 4 and line(j) == line(k) and k not in dup:
                    both = [q for q in here[names[j]] if q in here[names[k]]]
                    if len(both) >= .85 * len(here[names[j]]) and len(both) >= .6 * len(here[names[k]]):
                        dup[j] = k
        cand = [j for j in live if j not in dup]
        lead = drive = None
        why = {}
        if cand:
            top = max(cand, key=lambda j: F[i, j])
            lines = [j for j in cand if line(j) and w[j] >= .04 and c[j, 0] >= .08]
            high = {j: np.median([x["pitch"] for x in voices[names[j]] if x["pitch"] is not None and x["heard"] >= HEARD and x["sure"] >= SURE
                                  and a * g.per <= g.pos(x["t"] + .012) < b * g.per] or [48]) / 12 for j in lines}
            # among tones a listener follows what sounds on and what lies on top, as well as what strikes
            best = max(lines, key=lambda j: F[i, j] + SOUNDS_ON * c[j, 0] + ON_TOP * min(high[j], 7) + TUNE * c[j, 3], default=None)
            # if there is a tune at all, it leads and the pulse drives; a pulse leads only when it is alone
            lead = best if best is not None and w[best] >= .04 and c[best, 0] >= .08 else top
            pulses = [j for j in cand if j != lead and not line(j)] or [j for j in cand if j != lead and c[j, 9] > .5]
            drive = max(pulses, key=lambda j: w[j], default=None)
            if drive is not None and w[drive] < .1:
                drive = None
        for j, v in enumerate(names):
            if j not in live:
                role = "background" if c[j, 0] >= .06 else "-"
                y = "sounds on, hardly strikes" if role != "-" else ""
            elif j in dup:
                role, y = "doubles", f"same rhythm as {names[dup[j]]}"
            elif j == lead:
                role, y = "lead", ("a tune" if c[j, 3] > .4 else "tones, little movement" if line(j) else "a pulse, but nothing else is worth following")
                y += f", {c[j, 0]:.0%} of what you hear" + (", new here" if c[j, 5] > .1 else "")
            elif j == drive:
                role, y = "drive", "the strongest pulse"
            else:
                L = here[names[lead]] if lead is not None else {}
                free = [q for q in here[v] if not any(q + e in L for e in (-1, 0, 1))]
                if lead is not None and len(here[v]) >= 3 and len(free) >= .6 * len(here[v]) and w[j] >= .06:
                    role, y = "answer", "speaks where the lead is silent"
                elif w[j] >= .08:
                    role, y = "support", "joins in under the lead"
                else:
                    role, y = "background", "faint"
            r[v] = {"role": role, "why": y, "weight": round(float(w[j]), 3), "follow": round(float(F[i, j]), 2)}
        if lead is not None:
            rest = sorted((F[i, j] for j in cand if j != lead and line(j) == line(lead)), reverse=True)
            if rest and F[i, lead] - rest[0] < .04:
                k = next(names[j] for j in cand if F[i, j] == rest[0])
                r["_doubt"] = f"{names[lead]} and {k} are close for the lead"
        if lead is not None:
            hum = [j for j in cand if j != lead and line(j) and c[j, 8] > .25 and c[j, 3] > .25 and c[j, 0] >= .1 and c[j, 8] > 1.3 * c[lead, 8]]
            if hum:                                  # the known weak spot: a held tune loses to something that strikes more
                k = max(hum, key=lambda j: c[j, 0])
                r["_doubt"] = (r["_doubt"] + "; " if r.get("_doubt") else "") + f"{names[k]} holds a tune here: would you hum that instead?"
        out.append(r)
    return out


def alike(voices: dict, T: dict, g: Grid, secs: list[tuple[int, int]]) -> list[int | None]:
    """For each section, the earlier one that sounds the same (same voices striking at the same places in the bar), or None."""
    names = T["names"]
    P = []
    for a, b in secs:
        m = np.zeros((len(names), 4 * g.per))
        for j, v in enumerate(names):
            for x in voices[v]:
                if x["sure"] >= SURE and x["heard"] >= HEARD:
                    q = round(float(g.pos(x["t"] + .012)) * 4)
                    if a * 4 * g.per <= q < b * 4 * g.per:
                        m[j, q % (4 * g.per)] += np.sqrt(x["heard"])
        P.append((m / (b - a)).ravel())
    out: list = []
    for i in range(len(secs)):
        s = [float(P[i] @ P[k]) / (np.linalg.norm(P[i]) * np.linalg.norm(P[k]) + 1e-9) for k in range(i)]
        k = int(np.argmax(s)) if s else 0
        # as alike as two halves of one section usually are
        out.append(k if s and s[k] > .9 and secs[i][1] - secs[i][0] > 1 else None)
    return out


def grid_doubt(sounds: list[dict], g: Grid, span: int = 8) -> str:
    """Does the bar grid fit the song all the way through? Empty if so. A constant-tempo grid on a song that breathes ruins every
    address after it, silently, so this is looked at before anything else."""
    e = [(float(g.pos(x["t"])), min(x["heard"], 30)) for x in sounds if x["sure"] >= .8 and x["heard"] >= 2 * HEARD and not x["copy"]]
    if len(e) < 40:
        return "too few clear sounds to check the bar grid"
    p, w = np.array(e).T
    rows = []                                                    # per stretch: how well sounds sit on 8ths, triplets, 16ths, and with what lag
    for a in range(0, g.bars, span):
        m = (p >= a * g.per) & (p < (a + span) * g.per)
        if m.sum() >= 12:
            rows.append([a] + [(w[m] * np.exp(2j * np.pi * p[m] * n)).sum() / w[m].sum() for n in (2, 3, 4)])
    if not rows:
        return "too few clear sounds to check the bar grid"
    Z = np.array([r[1:] for r in rows])
    k = 0 if np.abs(Z[:, 0]).mean() >= np.abs(Z[:, 2]).mean() else 2        # busy music cancels out on 8ths, so take the pulse that fits
    step = np.angle(Z[1:, k] / (Z[:-1, k] + 1e-9)) if len(Z) > 1 else np.zeros(0)      # a wrong tempo turns steadily, stretch after stretch
    ok = np.abs(Z[:, k]) > .3
    slide = float(np.median(step[ok[1:] & ok[:-1]])) if (ok[1:] & ok[:-1]).sum() >= 2 else 0.0
    main = Z[:, k].sum()
    turn = np.abs(np.angle(Z[:, k] / (main + 1e-9)))
    if abs(slide) * (len(rows) - 1) > 2.5 and abs(slide) > .15:
        return f"THE BAR GRID DOES NOT FIT: it slides {'late' if slide > 0 else 'early'} all through the song, so the tempo is slightly wrong. Fix the grid before mapping"
    bad = [r[0] + 1 for r, z, t in zip(rows, Z, turn) if np.abs(z).max() < .25 or (t > 1.6 and abs(z[k]) > .3)]
    if len(bad) >= max(2, .2 * len(rows)):
        return f"THE BAR GRID DOES NOT FIT from about bar {bad[0]} ({len(bad)} of {len(rows)} stretches): the tempo may change. Fix the grid before mapping"
    three = [r[0] + 1 for r in rows if abs(r[2]) > max(abs(r[1]), abs(r[3])) + .1 and abs(r[2]) > .35]
    return f"triplet feel around bar {', '.join(map(str, three[:6]))}: 16ths will not fit there" if three else ""


def moves(stems: dict, sr: int, g: Grid, a: int, b: int) -> list[dict]:
    """Sounds that MOVE instead of start: a sustained source that ducks and swells back on every beat, or changes colour from
    beat to beat. They have no attack, so no list of strikes ever shows them. One row per source that does it in bars a..b (0-based)."""
    n, k = 4096, 8
    f = np.fft.rfftfreq(n, 1 / sr)
    band, w = (f > 60) & (f < 6000), np.hanning(n)
    f = f[band]
    beats = np.arange(a * g.per, b * g.per)
    P = {}
    for name, y in stems.items():
        rows = []
        for q in beats:
            for j in range(k):
                i = int(float(np.interp(q + j / k, np.arange(len(g.b)), g.b)) * sr) - n // 2
                x = np.asarray(y[max(i, 0):max(i, 0) + n], np.float64)
                rows.append(np.abs(np.fft.rfft(np.pad(x, (0, n - len(x))) * w))[band] ** 2)
        P[name] = np.array(rows).reshape(len(beats), k, -1)
    top = max(p.sum(2).mean() for p in P.values()) + 1e-12
    out = []
    for name, p in P.items():
        level = 10 * np.log10(p.sum(2) + 1e-12 * top)
        loud = 10 * np.log10(p.sum(2).mean() / top + 1e-12)
        if loud < -20 or len(beats) < 4:
            continue
        mean = level.mean(0)
        lo, hi = int(mean[:4].argmin()), int(mean.argmax())
        depth = float(mean.max() - mean[lo])
        same = float(np.mean([level[i, lo] < level[i, 3:].max() - .5 * depth for i in range(len(beats))]))
        if depth < 5 or hi <= lo + 1 or same < .75 or level[:, -1].mean() < mean[lo] + .4 * depth:
            continue                                     # a struck sound is loudest at once and dies away; this one comes back
        peak = f[p[:, 3:].sum(1).argmax(1)]              # its strongest pitch once it is back
        out.append({"src": name, "db": loud, "depth": depth, "back": hi / k, "same": same, "peak": peak})
    return sorted(out, key=lambda r: -r["db"])
