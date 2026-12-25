#!/usr/bin/env python
"""HEAR: what is in the song, at any depth. The first thing to open for a map, before any note.

    hear.py SONG                         the role map: who leads, drives, answers and rests in every section
    hear.py SONG 0:23-0:31               one section: every voice, its role and why, how it plays, in words (bars work too: 13-16)
    hear.py SONG 13-16 "e_guitar"        every sound of one voice (add --png for the picture)
    hear.py SONG --plan                  the plan sheet: a block per section with what is known, and the decisions left open
    hear.py SONG 0:24.98                 everything that starts or sounds at that instant, and how sure we are

Every sound has the same record, whatever made it: time, `heard` (percent of all you hear that changes as it starts; 2 is just
noticeable, 10 is a clear hit, 30 a slam), `sure` (is it really a new sound, 0-1), length, pitch if it has one, brightness, and whether it
copies a bigger sound in another track. A voice is a stream of alike sounds; its label is only the track it came from.
Doubts are printed. A role is a proposal: read the reason, correct it, then write the plan.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sounds as S  # noqa: E402
import voices as V  # noqa: E402

CACHE = HERE.parent / "outputs" / "ears" / "cache"
VERSION = 1
NOTE = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def mmss(t: float) -> str:
    t = round(max(t, 0), 1)
    return f"{int(t // 60)}:{t % 60:04.1f}"


def note(m) -> str:
    return "" if m is None else f"{NOTE[round(m) % 12]}{round(m) // 12 - 1}"


def listen(song: str, fresh: bool = False) -> dict:
    """Sounds, voices, sections and roles of a song. Kept on disk; the first time needs the separated tracks."""
    import songscore as SS
    from stemcache import stems_deformer
    sc = SS.load(song)
    f = CACHE / f"{pathlib.Path(sc['audio']).stem}.json"
    stamp = [VERSION, *(int((HERE / x).stat().st_mtime) for x in ("sounds.py", "ear_judge.npz") if (HERE / x).exists())]
    H = None
    if f.exists() and not fresh:
        H = json.loads(f.read_text())
        H = H if H.get("stamp") == stamp else None
    if H is None:
        raw = S.find({k: v for k, v in stems_deformer(pathlib.Path(SS.resolve_audio(song))).items()})
        H = {"stamp": stamp, "sounds": raw["sounds"], "dur": raw["dur"], "level": {k: [round(float(x), 2) for x in v[::8]] for k, v in raw["level"].items()}}
        CACHE.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(H))
    H["level"] = {k: np.array(v) for k, v in H["level"].items()}
    gr = sc["grid"]
    n = int((H["dur"] - gr["phase"]) / gr["spb"])
    return build(H, V.Grid(gr["phase"] + np.arange(n + 1) * gr["spb"], gr["beats_per_bar"]))


def build(H: dict, g: V.Grid) -> dict:
    vs = V.split(H["sounds"])
    T = V.table(vs, H, g)
    secs = V.sections(T)
    C = V.cues(vs, T, g, secs)
    return {**H, "grid": g, "voices": vs, "table": T, "sections": secs, "cues": C, "roles": V.roles(vs, T, g, secs, C)}


def where(h: dict, spec: str) -> tuple[int, int] | float:
    """'13-16' bars, '0:23-0:31' times (whole bars that touch it), '0:24.98' an instant."""
    g = h["grid"]
    sec = lambda x: (lambda p: 60 * float(p[0]) + float(p[1]))(x.split(":"))
    if ":" in spec and "-" in spec:
        a, b = map(sec, spec.split("-"))
        return max(int(g.pos(a) // g.per), 0), min(int(np.ceil(g.pos(b) / g.per - .05)), g.bars)
    if ":" in spec:
        return sec(spec)
    a, _, b = spec.partition("-")
    return int(a) - 1, int(b or a)


def plays(h: dict, v: str, a: int, b: int) -> str:
    """How a voice plays between bars a and b, in words: its rates, accents, breaks and repeats."""
    g = h["grid"]
    xs = [x for x in h["voices"][v] if x["sure"] >= V.SURE and x["heard"] >= V.HEARD and a * g.per <= g.pos(x["t"] + .012) < b * g.per]
    if not xs:
        return "silent"
    runs = V.rhythm(h["voices"][v], g, a, b)
    tot = {}
    for p, q, w in runs:
        tot[w] = tot.get(w, 0) + q - p
    big = sorted(tot, key=tot.get, reverse=True)
    out = ["mostly " + big[0] if tot[big[0]] < b * g.per - a * g.per else "all " + big[0]]
    at = lambda q: f"{int(q // g.per) + 1}.{int(q % g.per) + 1}"
    odd = [f"{w} at {at(p)}" + (f"-{at(q - 1)}" if q - p > 1 else "") for p, q, w in runs if w != big[0]]
    if odd:
        out.append(", ".join(odd[:6]) + (f" and {len(odd) - 6} more changes" if len(odd) > 6 else ""))
    h_ = np.array([x["heard"] for x in xs])
    cell = np.array([round(float(g.pos(x["t"] + .012)) * 4) % (4 * g.per) for x in xs])
    loud = {c: h_[cell == c].mean() * min(1, (cell == c).sum() / max(1, .5 * (b - a))) for c in set(cell)}
    top = sorted([c for c in loud if loud[c] > 1.5 * np.median(h_)], key=lambda c: -loud[c])[:4]
    if top:
        out.append("accents on " + ", ".join(f"{c // 4 + 1}{('', '.1', ' and', '.3')[c % 4]}" for c in sorted(top)))
    late = V.habit(h["voices"][v], g) * (g.b[1] - g.b[0]) * 1000
    if abs(late) > 15:
        out.append(f"sits {abs(late):.0f} ms {'behind' if late > 0 else 'ahead of'} the beat")
    held = [f"{at(round(float(g.pos(x['t'])) * 2) / 2)} ({x['len']:.1f} s)" for x in xs if x["len"] > .6 * (g.b[1] - g.b[0]) and x["heard"] >= 5]
    if held and len(held) < .75 * len(xs):
        out.append("held at " + ", ".join(held[:8]))
    ln = np.median([x["len"] for x in xs])
    out.append("short" if ln < .12 else "rings on" if ln > .5 else "medium length")
    m = [x["pitch"] for x in xs if x["pitch"] is not None and x["tone"] > V.TONE]
    if len(m) > .4 * len(xs):
        out.append(f"{note(min(m))} to {note(max(m))}" if max(m) - min(m) >= 1 else f"on {note(m[0])}")
    return "; ".join(out)


def show_song(h: dict) -> str:
    g, T = h["grid"], h["table"]
    names = [v for v in T["names"] if any(r[v]["role"] != "-" for r in h["roles"])]
    names.sort(key=lambda v: -sum(r[v]["weight"] * (b - a) for r, (a, b) in zip(h["roles"], h["sections"])))
    mark = {"lead": "LEAD", "drive": "driv", "answer": "answ", "support": "supp", "background": " .  ", "doubles": " =  ", "-": "    "}
    size = np.array([T["hit"][a:b].sum(1).mean() for a, b in h["sections"]])
    size = 1 + 9 * (size - size.min()) / (np.ptp(size) + 1e-6)
    out = ["The role map. LEAD: what a listener follows. driv: the pulse under it. answ: speaks in the lead's gaps. supp: helps. = copies another voice.  . barely there.",
           f"{'bars':>9s} {'time':>7s} {'size':>4s} {'like':>5s}  {'who leads':14s}{'who drives':14s}" + " ".join(f"{v[:12]:>12s}" for v in names[:8])]
    who = lambda r, x: next((v for v in T["names"] if r[v]["role"] == x), "-")
    for (a, b), r, z, k in zip(h["sections"], h["roles"], size, V.alike(h["voices"], T, g, h["sections"])):
        out.append(f"{a + 1:4d}-{b:<4d} {mmss(g.time(a + 1)):>7s} {z:4.0f} {'' if k is None else h['sections'][k][0] + 1:>5}  {who(r, 'lead'):14s}{who(r, 'drive'):14s}"
                   + " ".join(f"{mark[r[v]['role']]:>8s} {100 * r[v]['weight']:3.0f}" for v in names[:8]) + (f"   ? {r['_doubt']}" if r.get("_doubt") else ""))
    if (d := V.grid_doubt(h["sounds"], g)):
        out.insert(0, "!! " + d)
    out.append("Numbers: percent of everything struck there. size: how much happens, 1-10. like: sounds like the section that starts at that bar.")
    out.append("Open a section for how each voice plays: hear.py SONG 13-16")
    return "\n".join(out)


def show_section(h: dict, a: int, b: int) -> str:
    g = h["grid"]
    secs = V.sections_within(h["sections"], a, b)
    C = V.cues(h["voices"], h["table"], g, [(a, b)])
    r = V.roles(h["voices"], h["table"], g, [(a, b)], C)[0]
    out = [f"bars {a + 1}-{b}, {mmss(g.time(a + 1))}-{mmss(g.time(b + 1))}" + (f"   (section borders inside: {', '.join(str(x + 1) for x in secs)})" if secs else "")]
    vs = sorted((v for v in h["table"]["names"] if r[v]["role"] != "-"), key=lambda v: (("lead", "drive", "answer", "support", "background", "doubles").index(r[v]["role"]), -r[v]["weight"]))
    for v in vs:
        out.append(f"{r[v]['role'].upper():10s} {v:16s} {100 * r[v]['weight']:3.0f}% of the strikes  ({r[v]['why']})")
        if r[v]["role"] not in ("background", "doubles"):
            out.append(f"{'':11s}{plays(h, v, a, b)}")
            for bar in range(a, b):
                row = [" "] * 16
                for x in h["voices"][v]:
                    p = float(g.pos(x["t"] + .012)) - bar * g.per
                    i = round(p * 4)
                    if 0 <= i < 16 and x["heard"] >= V.HEARD:
                        c = "?" if x["sure"] < V.SURE else "#" if x["heard"] >= 12 else "+" if x["heard"] >= 5 else "."
                        row[i] = max(row[i], c, key=" ?.+#".index)
                out.append(f"{'':11s}{bar + 1:3d} |" + "|".join("".join(row[i:i + 4]) for i in range(0, 16, 4)) + "|")
    if r.get("_doubt"):
        out.append("DOUBT: " + r["_doubt"])
    out.append("# a hit (12% or more of all you hear)  + clear  . soft  ? may not be a new sound")
    return "\n".join(out)


def show_moves(song: str, h: dict, a: int, b: int) -> str:
    """The lines for sounds that swell or bend on the beat; empty if none."""
    import songscore as SS
    from stemcache import stems_deformer
    g, out = h["grid"], []
    for r in V.moves(stems_deformer(pathlib.Path(SS.resolve_audio(song))), S.SR, g, a, b):
        out.append(f"MOVES      {r['src']:16s} ducks {r['depth']:.0f} dB on the beat and swells back by {r['back']:.2f} of it, {100 * r['same']:.0f}% of beats; {abs(r['db']):.0f} dB under the loudest source")
        for i in range(0, len(r["peak"]), g.per):
            out.append(f"{'':11s}{a + 1 + i // g.per:3d} strongest pitch per beat, Hz: " + " ".join(f"{x:5.0f}" for x in r["peak"][i:i + g.per]))
    return "\n".join(out + ["MOVES = no attack, so it is in no strike count, but a listener feels it bounce: let the swings' height or direction follow it."]) if out else ""


def show_voice(h: dict, v: str, a: int, b: int) -> str:
    g = h["grid"]
    name = next((n for n in h["voices"] if n == v), None) or next((n for n in h["voices"] if v in n), None)
    if not name:
        return f"no voice {v!r}; there are: {', '.join(h['voices'])}"
    out = [f"{name}, bars {a + 1}-{b}: {plays(h, name, a, b)}", f"{'where':>9s} {'time':>8s} {'off':>5s} {'heard':>6s} {'sure':>5s} {'long':>5s}  pitch  bright"]
    for x in h["voices"][name]:
        p = float(g.pos(x["t"] + .012))
        if a * g.per - .1 <= p < b * g.per - .1:
            q = round(p * 4)
            out.append(f"{q // 16 + 1:3d}.{q % 16 // 4 + 1}.{q % 4}  {int(x['t'] // 60)}:{x['t'] % 60:05.2f} {(p - q / 4) * (g.b[1] - g.b[0]) * 1000:+4.0f}ms {x['heard']:5.1f}% {x['sure']:5.2f} {x['len']:5.2f}  {note(x['pitch']) if x['tone'] > V.TONE else '-':5s} {x['bright']:5d} Hz"
                       + ("  " + "#" * min(int(x["heard"] / 2), 25)) + (f"  copy of {x['copy']}" if x["copy"] else ""))
    return "\n".join(out)


def show_instant(h: dict, t: float) -> str:
    g = h["grid"]
    p = float(g.pos(t))
    out = [f"{mmss(t)} = bar {int(p // g.per) + 1}, beat {p % g.per + 1:.2f}", "starts within 80 ms:"]
    near = sorted((x for x in h["sounds"] if abs(x["t"] - t) < .08), key=lambda x: -x["heard"])
    out += [f"  {x.get('voice', x['src']):16s} {(x['t'] - t) * 1000:+4.0f} ms  heard {x['heard']:4.1f}%  sure {x['sure']:.2f}  {note(x['pitch']) if x['tone'] > V.TONE else 'no pitch':8s}"
            + (f" copy of {x['copy']}" if x["copy"] else "") for x in near] or ["  nothing"]
    i = int(t / h["dur"] * len(next(iter(h["level"].values()))))
    lv = sorted(((float(v[min(i, len(v) - 1)]), k) for k, v in h["level"].items()), reverse=True)
    out.append("sounding: " + ", ".join(f"{k} {x:.0f}%" for x, k in lv if x > 3))
    return "\n".join(out)


def sheet(h: dict) -> str:
    """The plan to fill in: one block per section, what is known already written down, what the mapper must decide left open."""
    g, T = h["grid"], h["table"]
    size = np.array([T["hit"][a:b].sum(1).mean() for a, b in h["sections"]])
    size = 1 + 9 * (size - size.min()) / (np.ptp(size) + 1e-6)
    out = ["WISH (what the user wants: dense or light, whose part to feel, how showy): ...", "THE JOURNEY in two sentences (what does it build to, where does it breathe): ...", ""]
    before: set = set()
    for (a, b), r, z, k in zip(h["sections"], h["roles"], size, V.alike(h["voices"], T, g, h["sections"])):
        now = {v for v in T["names"] if r[v]["role"] in ("lead", "drive", "answer", "support")}
        out.append(f"## {a + 1}-{b}  {mmss(g.time(a + 1))}-{mmss(g.time(b + 1))}  size {z:.0f}" + (f"  sounds like {h['sections'][k][0] + 1}-{h['sections'][k][1]}" if k is not None else ""))
        for role in ("lead", "drive", "answer"):
            for v in (v for v in T["names"] if r[v]["role"] == role):
                out.append(f"{role}: {v}. {plays(h, v, a, b)}")
        ch = [f"in: {', '.join(sorted(now - before))}"] * bool(now - before) + [f"out: {', '.join(sorted(before - now))}"] * bool(before - now)
        if a and ch:
            out.append("changes: " + "; ".join(ch))
        if r.get("_doubt"):
            out.append("DOUBT, settle it: " + r["_doubt"])
        out += ["hands (who has the lead, what does the other do): ...", "movement (one idea, and what is bigger or smaller than the section before): ...", ""]
        before = now
    return "\n".join(out)


def why(h: dict, notes: list[dict], a: int, b: int) -> tuple[list[dict], dict]:
    """For every cut between bars a and b: the sound it plays, whose it is and that voice's role. Same-time cuts of both hands count once each."""
    g, sp = h["grid"], float(np.median(np.diff(h["grid"].b)))
    secs = h["sections"]
    out, used = [], set()
    late = {v: V.habit(xs, g) * sp for v, xs in h["voices"].items()}
    pool = sorted((x["t"] - late.get(x.get("voice"), 0.0), i) for i, x in enumerate(h["sounds"]) if x.get("voice"))
    T = np.array([x[0] for x in pool])
    seen = set()
    for n in sorted(notes, key=lambda n: (n["t"], n["c"])):
        k = int(g.pos(n["t"] + .02) // g.per)
        if not a <= k < b or (round(n["t"], 2), n["c"]) in seen:
            continue
        seen.add((round(n["t"], 2), n["c"]))
        r = h["roles"][next((i for i, (p, q) in enumerate(secs) if p <= k < q), -1)]
        best = None
        for j in range(*np.searchsorted(T, [n["t"] - .06, n["t"] + .06])):
            x = h["sounds"][pool[j][1]]
            role = r.get(x["voice"], {}).get("role", "-")
            score = x["heard"] * (1 if x["sure"] >= V.SURE else .1) * {"lead": 3, "drive": 1.5}.get(role, 1)
            if best is None or score > best[0]:
                best = (score, x, role, (T[j] - n["t"]) * 1000)
        ok = best and best[1]["sure"] >= V.SURE and best[1]["heard"] >= V.HEARD
        out.append({**n, "sound": best[1] if best else None, "role": best[2] if ok else "doubtful" if best else "nothing", "off": best[3] if best else None})
        if ok:
            used.add(id(best[1]))
    return out, used


def weight(h: dict, W: list[dict], s) -> list[str]:
    """Do the big gestures (both hands at once) fall on the big moments? Everything that starts at an instant, added up."""
    at: dict = {}
    for w in W:
        at.setdefault(round(w["t"], 2), []).append(w)
    if len(at) < 8:
        return []
    T = np.array([x["t"] for x in h["sounds"]])
    H = np.array([x["heard"] * (x["sure"] >= V.SURE) for x in h["sounds"]])
    big = {t: float(H[(T > t - .05) & (T < t + .07)].sum()) for t in at}
    both = [t for t in at if len({w["c"] for w in at[t]}) == 2]
    lo, hi = np.percentile(list(big.values()), [35, 90])
    name = lambda t: s.addr(at[t][0]["b"])
    out = []
    if (x := [name(t) for t in both if big[t] <= lo]):
        out.append(f"both hands on one of the smaller moments: {' '.join(x[:10])}")
    if both and (x := [name(t) for t in at if big[t] >= hi and t not in both]):
        out.append(f"one hand on one of the biggest moments: {' '.join(x[:10])} (a stack or a wide swing may already do it)")
    return out


def report(s, spec: str | None) -> str:
    """For a map session: the map held against the song. Which sound does each cut play, and which of the lead's sounds are left out?"""
    h = listen(s.meta["audio"])
    g = h["grid"]
    # in 16ths from bar 1, so a small difference between the map's and the song's zero cannot shift anything
    notes = [{"t": float(np.interp((n["b"] - s.off), np.arange(len(g.b)), g.b)), "c": n["c"], "b": n["b"]} for n in s.map().notes if n["b"] >= s.off - .1]
    whole = spec is None
    a, b = (0, g.bars) if whole else where(h, spec)
    W, _ = why(h, notes, a, b)
    out = [] if whole else [show_section(h, a, b), ""]
    out.append(f"{'bars':>8s}  what the cuts play" + " " * 37 + "the lead's own sounds: played / all clear ones")
    parts = [(p, q) for p, q in h["sections"] if q > a and p < b] if whole else [(k, k + 1) for k in range(a, b)]
    for p, q in parts:
        k = [w for w in W if p <= int(g.pos(w["t"] + .02) // g.per) < q]
        if not k:
            out.append(f"{p + 1:4d}-{q:<3d}  no cuts")
            continue
        cnt = {}
        for w in k:
            cnt[w["role"]] = cnt.get(w["role"], 0) + 1
        r = h["roles"][next(i for i, (x, y) in enumerate(h["sections"]) if x <= p < y)]
        lead = next((v for v in h["voices"] if r[v]["role"] == "lead"), None)
        late = V.habit(h["voices"][lead], g) * float(np.median(np.diff(g.b))) if lead else 0
        xs = [x for x in h["voices"].get(lead, []) if x["sure"] >= V.SURE and p <= int(g.pos(x["t"] - late + .02) // g.per) < q]
        ref = np.percentile([x["heard"] for x in xs], 80) if xs else 0
        xs = [x for x in xs if x["heard"] >= max(V.HEARD, .2 * ref)]
        t = np.array([w["t"] for w in k])
        left = [x for x in xs if np.abs(t - (x["t"] - late)).min() > .06]
        def addr(x):
            z = round(float(g.pos(x["t"] - late)) * 4)
            return f"{z // 16 + 1}.{z % 16 // 4 + 1}.{z % 4}"
        out.append(f"{p + 1:4d}-{q:<3d}  " + ", ".join(f"{m} {n}" for m, n in sorted(cnt.items(), key=lambda z: -z[1])).ljust(54) + f"  {lead}: {len(xs) - len(left)}/{len(xs)}"
                   + (f"  not played: {' '.join(addr(x) for x in sorted(left, key=lambda x: -x['heard'])[:8])}" if left and not whole else ""))
        bad = [w for w in k if w["role"] in ("nothing", "doubtful")]
        if bad and not whole:
            out.append(f"{'':10s}NO SOUND A LISTENER NOTICES: " + " ".join(f"{s.addr(w['b'])}{'LR'[w['c']]}" for w in bad))
    if not whole:
        out += weight(h, W, s)
    n = max(len(W), 1)
    bad = sum(w["role"] in ("nothing", "doubtful") for w in W)
    out.append(f"{bad} of {n} cuts ({bad / n:.0%}) play nothing a listener clearly notices. Each needs a reason or goes. A left-out sound of the lead is a choice to be able to explain, not an error.")
    return "\n".join(out)


def picture(h: dict, song: str, a: int, b: int, voices: list[str], cuts: list | None = None) -> pathlib.Path:
    """One strip per voice: its track's spectrogram, with every sound as a bar as tall as it is heard; doubtful ones hollow. Human eyes and model eyes."""
    import librosa
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import songscore as SS
    from stemcache import stems_deformer
    g, st = h["grid"], stems_deformer(pathlib.Path(SS.resolve_audio(song)))
    t0, t1 = g.time(a + 1), g.time(b + 1)
    fig, ax = plt.subplots(len(voices) + bool(cuts), 1, figsize=(18, 2.3 * len(voices) + (1.2 if cuts else 0)), sharex=True, squeeze=False, facecolor="#0c0d12")
    for x, v in zip(ax[:, 0], voices):
        y = st[h["voices"][v][0]["src"]][max(int((t0 - .05) * S.SR), 0):int(t1 * S.SR)]
        D = librosa.amplitude_to_db(librosa.feature.melspectrogram(y=y, sr=S.SR, n_fft=1024, hop_length=128, n_mels=96, fmax=9000) ** .5, ref=np.max, top_db=55)
        s0 = max(t0 - .05, 0)
        x.imshow(D, origin="lower", aspect="auto", cmap="magma", extent=(s0, s0 + D.shape[1] * 128 / S.SR, 0, 1), alpha=.75)
        for q in h["voices"][v]:
            if t0 - .05 <= q["t"] < t1 and q["heard"] >= 1:
                ok = q["sure"] >= V.SURE and q["heard"] >= V.HEARD
                x.plot([q["t"]] * 2, [0, min(q["heard"] / 25, 1)], color="#7CFC9A" if ok else "#999", lw=3 if ok else 1, ls="-" if ok else ":")
        x.set_ylabel(v, color="w"); x.set_yticks([])
    if cuts:
        for t, c in cuts:
            ax[-1, 0].plot([t] * 2, [0, 1] if c else [-1, 0], color="#3aa0ff" if c else "#ff4d5e", lw=3)
        ax[-1, 0].set_ylabel("cuts R / L", color="w"); ax[-1, 0].set_yticks([]); ax[-1, 0].set_facecolor("#15161d")
    for x in ax[:, 0]:
        x.set_xlim(t0 - .05, t1); x.tick_params(colors="w")
        for i in range(a * g.per, b * g.per + 1):
            x.axvline(g.b[min(i, len(g.b) - 1)], color="w", lw=1.2 if i % g.per == 0 else .3, alpha=.7)
    ax[-1, 0].set_xticks([g.time(i + 1) for i in range(a, b)], [f"bar {i + 1}  {mmss(g.time(i + 1))}" for i in range(a, b)])
    out = CACHE.parent / "pictures" / f"{re.sub(r'[^A-Za-z0-9]+', '_', song)}_{a + 1:03d}-{b:03d}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(out, dpi=80, facecolor=fig.get_facecolor()); plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song"); ap.add_argument("where", nargs="?"); ap.add_argument("voice", nargs="?")
    ap.add_argument("--png", action="store_true"); ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--plan", action="store_true", help="the plan sheet to fill in, one block per section")
    a = ap.parse_args()
    h = listen(a.song, a.fresh)
    if a.plan:
        print(sheet(h))
        return 0
    if not a.where:
        print(show_song(h))
        return 0
    w = where(h, a.where)
    if a.png and not isinstance(w, float):
        vs = [n for n in h["voices"] if a.voice and a.voice in n] or sorted(h["voices"], key=lambda v: -sum(x["heard"] for x in h["voices"][v] if x["sure"] >= V.SURE and w[0] <= h["grid"].pos(x["t"]) / h["grid"].per < w[1]))[:5]
        print(picture(h, a.song, *w, vs))
        return 0
    if not isinstance(w, float) and not a.voice and (m := show_moves(a.song, h, *w)):
        print(m)
    print(show_instant(h, w) if isinstance(w, float) else show_voice(h, a.voice, *w) if a.voice else show_section(h, *w))
    return 0


if __name__ == "__main__":
    sys.exit(main())
