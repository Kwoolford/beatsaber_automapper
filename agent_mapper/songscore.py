#!/usr/bin/env python
"""THE SONG SCORE v2 — what every instrument does, bar by bar. The toolkit's ears (docs/TOOLKIT_PLAN.md v0.1).

The mapper (an agent) cannot hear. This file is how it reads a song instead: DeFormer splits the mix into
12 stems, and each stem becomes events on the song's own bar grid.

    stem kinds    drums         every hit, typed kick / snare / hat / crash, with velocity
                  pitched       bass vocals piano ac_guitar e_guitar wind pitched_perc keys sitar strings:
                                notes (time, length, MIDI pitch, salience) by basic-pitch, polyphonic
                  events        sfx: onsets with strength (no pitch: risers, hits, sweeps)
    plus          vocals carry the lyric word sung on each note (whisper; `~` = the word is still held)
                  beats / bars from the tempo fit, sections with which ones repeat, energy per bar,
                  and each stem's level per bar relative to the whole mix (dB)

Everything is a FACT to read, never a score of the song or a rule for the map.

★**Levels are how to tell playing from leakage.** Separation is never perfect: a quiet stem holds a faint
copy of the loud ones, and basic-pitch will transcribe that copy. Every note therefore carries `db` = its
stem's loudness against the mix while it sounds. The cached data keeps everything; the bar view folds an
instrument away when it is far below the mix in that bar (shown as "faint: …" so nothing is hidden).

One cached file per song: `outputs/songscore_cache/<song>.json` (compact lists, readable by eye).

Usage (from the repo root, the automapper venv):
    python agent_mapper/songscore.py 1f767                    # overview: one row per bar
    python agent_mapper/songscore.py 1f767 --bars 33-36       # what each instrument does, 1/16 cells
    python agent_mapper/songscore.py "data/test_songs/x.mp3" --bars 1-4 --sub 3   # triplet cells
    python agent_mapper/songscore.py 1f767 --listen bass --bars 33-36   # write a clip to hear
    python agent_mapper/songscore.py 1f767 --npz out.npz      # arrays (see to_arrays)
    python agent_mapper/score.py --song 1f767 --bars 33-36    # same view through score.py

In Python:  from songscore import load, bars_text, to_arrays
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import sys
import zipfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

CACHE = REPO / "outputs" / "songscore_cache"
LISTEN = REPO / "outputs" / "listen"
VERSION = 2
PITCHED = ("bass", "vocals", "piano", "ac_guitar", "e_guitar", "wind", "pitched_perc", "keys",
           "sitar", "strings")
ORDER = ("drums", "bass", "vocals", "e_guitar", "ac_guitar", "piano", "keys", "strings", "wind",
         "pitched_perc", "sitar", "sfx")
SHORT = {"drums": "drums", "bass": "bass", "vocals": "vocals", "e_guitar": "e.gtr", "ac_guitar": "ac.gtr",
         "piano": "piano", "keys": "keys", "strings": "strings", "wind": "wind", "pitched_perc": "p.perc",
         "sitar": "sitar", "sfx": "sfx"}
FAINT_DB = -30.0          # bar view only: a stem this far under the mix in a bar is listed as faint
HOP = 512


# ───────────────────────────────────────────────────────────── finding the song
def resolve_audio(spec: str) -> pathlib.Path:
    p = pathlib.Path(spec)
    if p.suffix.lower() == ".zip" and p.is_file():
        if p.parent.name != "topmaps":
            return _song_from_map(p, map_name(p))
        spec = map_name(p)                                   # a top map: its song may be here and scored already
    elif p.is_file():
        return p
    for d in ("data/eval_songset", "data/test_songs"):
        for ext in (".ogg", ".egg", ".mp3", ".wav", ".flac"):
            q = REPO / d / f"{spec}{ext}"
            if q.exists():
                return q
    hits = sorted((REPO / "data").glob(f"*/{spec}*"))
    hits = [h for h in hits if h.suffix.lower() in (".ogg", ".egg", ".mp3", ".wav", ".flac")]
    if hits:
        return hits[0]
    zips = sorted((REPO / "data" / "topmaps").glob(f"{spec}_*.zip"))
    if zips:
        return _song_from_map(zips[0], spec)
    raise FileNotFoundError(f"no audio for {spec!r} (give a path to an audio file, the name of a song in data/test_songs or "
                            "data/eval_songset, or the id of a map in data/topmaps)")


def map_name(path: pathlib.Path) -> str:
    """The name a map file's song gets in data/test_songs: the id for a top map, else the file's own name."""
    return path.stem.split("_")[0] if path.parent.name == "topmaps" else re.sub(r"[^\w-]+", "_", path.stem)


def _same_song(data: bytes) -> pathlib.Path | None:
    """The song file here that sounds the same (another encoding counts): its score is reused instead of made again."""
    import io

    import soundfile as sf

    def part(f):                                   # 10 s from the middle, one channel
        with sf.SoundFile(f) as x:
            x.seek(max(len(x) // 2 - 5 * x.samplerate, 0))
            return x.read(10 * x.samplerate, always_2d=True).mean(1)
    try:
        me = sf.info(io.BytesIO(data))
        mine = part(io.BytesIO(data))
    except Exception:  # noqa: BLE001 — a format soundfile can't read: score it as a new song
        return None
    for d in ("data/eval_songset", "data/test_songs"):
        for q in sorted((REPO / d).glob("*")):
            if q.suffix.lower() not in (".ogg", ".egg", ".mp3", ".wav", ".flac"):
                continue
            try:
                i = sf.info(str(q))
                if i.samplerate != me.samplerate or abs(i.duration - me.duration) > .1:
                    continue
                other = part(str(q))
            except Exception:  # noqa: BLE001
                continue
            n = min(len(mine), len(other))
            if n and np.corrcoef(mine[:n], other[:n])[0, 1] > .98:
                return q
    return None


def _song_from_map(path: pathlib.Path, sid: str) -> pathlib.Path:
    """Only the song out of a published map, into data/test_songs: nothing of its notes is read or shown."""
    with zipfile.ZipFile(path) as z:
        info = json.loads(z.read(next(n for n in z.namelist() if n.lower().split("/")[-1] == "info.dat")).decode("utf-8-sig"))
        name = pathlib.PurePosixPath(info["_songFilename"]).name
        src = next(n for n in z.namelist() if n.endswith(name))
        out = REPO / "data" / "test_songs" / f"{sid}{pathlib.PurePosixPath(name).suffix.lower()}"
        out.parent.mkdir(parents=True, exist_ok=True)
        data = z.read(src)
        known = _same_song(data)
        if known:
            return known
        if out.exists() and out.read_bytes() != data:         # another song has this name: leave it alone
            out = out.with_stem(f"{sid}-map")
        if not out.exists() or out.read_bytes() != data:
            tmp = out.with_name(f".{out.name}.{os.getpid()}")
            tmp.write_bytes(data)
            tmp.replace(out)                                 # whole or not at all: another command may be reading
    return out


# ───────────────────────────────────────────────────────────── building
def _frame_db(y: np.ndarray) -> np.ndarray:
    import librosa
    r = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP, center=True)[0]
    return 20 * np.log10(r + 1e-7)


def _span_db(fdb: np.ndarray, t0: float, t1: float, sr: int) -> float:
    i0 = int(t0 * sr / HOP)
    i1 = max(int(math.ceil(t1 * sr / HOP)), i0 + 1)
    seg = fdb[i0:i1]
    if not len(seg):
        return -140.0
    return float(10 * np.log10(np.mean(10 ** (seg / 10)) + 1e-14))


DRUM_BANDS = {"low": (20, 150), "body": (150, 1000), "snap": (1000, 5000), "air": (7000, 11025)}


def _drums(y: np.ndarray, sr: int) -> list:
    """Every kit hit from the drum stem, by BAND, so overlapping pieces are all kept.

    A single onset list labelled by clustering (percussion.py, made for Demucs stems) gave 1f767 47 kicks
    against 437 snares and could not say "kick and snare together", which rock does on every backbeat.
    Here each band gets its own onsets: low (<150 Hz) = kick, snap (1-5 kHz) with body = snare, air
    (>7 kHz) = hat or crash, told apart by how long the air band rings. All levels are relative to the
    song's own drum stem (absolute thresholds do not transfer between mixes). A kick's beater click also
    reaches the body and snap bands, so a snare must stand out over the low band there (body +4 dB or
    snap +6 dB). Measured 2026-12-21 (snares on beats 2/4): 1f913 0.37 → 0.6-0.75; 1f767 has a kick on
    every beat and shows no backbeat in any band, so its snare line is the least sure.
    """
    import librosa
    hop = 256
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop)) ** 2
    fr = librosa.fft_frequencies(sr=sr, n_fft=2048)
    E = {b: 10 * np.log10(S[(fr >= lo) & (fr < hi)].sum(0) + 1e-10) for b, (lo, hi) in DRUM_BANDS.items()}
    ref = {b: np.percentile(e, 95) for b, e in E.items()}
    fps = sr / hop

    def onsets(b):
        flux = np.maximum(np.diff(E[b], prepend=E[b][0]), 0)
        return librosa.onset.onset_detect(onset_envelope=flux, sr=sr, hop_length=hop, units="frames",
                                          backtrack=False, pre_max=3, post_max=3, wait=4)

    def peak(b, i):
        return float(E[b][i:i + 4].max() - ref[b])

    on = {b: onsets(b) for b in DRUM_BANDS}
    # merge band onsets that are within 35 ms into one hit
    ev = sorted((int(i), b) for b in on for i in on[b])
    hits: list[dict] = []
    for i, b in ev:
        if hits and i - hits[-1]["i"] <= int(0.035 * fps):
            hits[-1]["bands"].add(b)
        else:
            hits.append({"i": i, "bands": {b}})
    for h in hits:
        i = h["i"]
        h["lv"] = {b: peak(b, i) for b in DRUM_BANDS}
        j = min(i + int(0.25 * fps), len(E["air"]) - 1)
        h["ring"] = float(E["air"][j] - E["air"][i:i + 4].max())      # dB the air band fell in 250 ms
    out = []
    for h in hits:
        lv, labs = h["lv"], []
        if "low" in h["bands"] and lv["low"] > -12:
            labs.append(("kick", lv["low"]))
        # snare: body or snap stands out over the low band (a kick's own click/body does not)
        if (("body" in h["bands"] and lv["body"] - lv["low"] > 4) or
                ("snap" in h["bands"] and lv["snap"] - lv["low"] > 6)) and max(lv["body"], lv["snap"]) > -12:
            labs.append(("snare", max(lv["body"], lv["snap"])))
        if "air" in h["bands"] and lv["air"] > -15:
            labs.append(("crash" if h["ring"] > -3 and lv["air"] > -6 else "hat", lv["air"]))
        t = round(h["i"] / fps, 3)
        for p, v in labs:
            out.append([t, p, round(float(np.clip(10 ** (v / 20), 0, 1.5)), 2)])
    return out


def _events(y: np.ndarray, sr: int) -> list:
    import librosa
    on = librosa.onset.onset_detect(y=y, sr=sr, units="time", backtrack=True)
    if len(on) == 0:
        return []
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=128)
    e = env[np.clip((on * sr / 128).astype(int), 0, len(env) - 1)]
    e = e / (np.percentile(e, 95) + 1e-9)
    return [[round(float(t), 3), round(float(min(v, 1.5)), 2)] for t, v in zip(on, e)]


def _pitched(y: np.ndarray, sr: int, tmp: pathlib.Path) -> list:
    import soundfile as sf
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict
    sf.write(str(tmp), y, sr)
    try:
        _, _, ev = predict(str(tmp), ICASSP_2022_MODEL_PATH)
    finally:
        tmp.unlink(missing_ok=True)
    return [[round(float(e[0]), 3), round(float(e[1] - e[0]), 3), int(round(float(e[2]))),
             round(float(e[3]), 2)] for e in sorted(ev, key=lambda e: (e[0], e[2]))]


def _pitched_all(st: dict, sr: int, tmp_dir: pathlib.Path, stem: str, workers: int = 4) -> dict[str, list]:
    """`_pitched` on every pitched stem, a few at a time in their own processes (each stem is independent, so the
    notes are the same as one after another; this is the slowest part of a new song)."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    ks = [k for k in PITCHED if k in st]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        jobs = {k: ex.submit(_pitched, st[k], sr, tmp_dir / f"{stem}.{k}.wav") for k in ks}
        return {k: j.result() for k, j in jobs.items()}


def _attach_words(notes: list, words: list) -> None:
    """Append the lyric word to each vocal note: the word on its first note, `~` while the word is held."""
    j, seen = 0, set()
    for n in notes:
        t = n[0]
        while j < len(words) and words[j][1] < t:
            j += 1
        w = ""
        if j < len(words) and words[j][0] - 0.05 <= t <= words[j][1]:
            w = words[j][2] if j not in seen else "~"
            seen.add(j)
        n.append(w)


def refit_on_drums(g: dict, hits: list) -> tuple[dict, str]:
    """The grid checked against kick, snare and crash in 14 s windows. Returns the grid and a note for its `source`.

    Windows, because a song can jump (an edit, a half-beat bar): one tempo fitted over the jump is wrong everywhere (2ab5b: 140.08 from
    the onset fit, 139.87 from the whole song's drums, 140.0 inside every window, with half-beat jumps at about 1:20 and 2:20).
    The tempo changes only when the windows agree clearly better on another one. Jumps are reported, not followed."""
    t = np.array([h[0] for h in hits if h[1] in ("kick", "snare", "crash")])
    win = [w for a in np.arange(0, t.max() if len(t) else 0, 14.0) for w in [t[(t >= a) & (t < a + 14)]] if len(w) >= 12]
    if len(win) < 4:
        return g, ""
    z = lambda w, bpm: np.exp(2j * np.pi * w * bpm / 60 * 2).mean()          # on the 8th grid
    fit = lambda bpm: float(np.mean([abs(z(w, bpm)) for w in win]))
    # slope of the phase inside runs of neighbouring windows: finer than the windows themselves
    def slide(bpm):
        a = np.angle([z(w, bpm) for w in win]) / (4 * np.pi)                 # beats
        d = np.diff(a)
        d = (d + .25) % .5 - .25
        return d, a
    bpm = g["bpm"]
    d, _ = slide(bpm)
    step = np.diff([w.mean() for w in win])
    better = bpm - float(np.median(d / step)) * 60
    note = ""
    from beatsaber_automapper.data.tempo import snap_bpm
    better = snap_bpm(better)
    off = abs(better - bpm) / 60 * float(t.max())                             # beats of drift by the end
    if off > .2 and fit(better) > fit(bpm) - .02:
        spb = 60 / better
        first = np.exp(2j * np.pi * win[0] * better / 60).mean()
        g = {**g, "bpm": better, "spb": spb, "slot": spb / 4, "bar_s": spb * 4, "phase": float(np.angle(first) / (2 * np.pi) * spb)}
        note, bpm = f", refitted on the drums from {bpm:.2f}", better
    a = [np.angle(np.exp(2j * np.pi * w * bpm / 60).mean()) / (2 * np.pi) for w in win if abs(np.exp(2j * np.pi * w * bpm / 60).mean()) > .45]
    m = [w.mean() for w in win if abs(np.exp(2j * np.pi * w * bpm / 60).mean()) > .45]
    jumps = [f"{int(m[k + 1] // 60)}:{int(m[k + 1] % 60):02d}" for k in range(len(a) - 1) if abs((a[k + 1] - a[k] + .5) % 1 - .5) > .15]
    if jumps:
        note += "; THE BEAT MOVES before " + ", ".join(jumps) + ": bars after that are off this grid"
    return g, note


def bar_levels(st: dict, m, bar_t: list, mix_db=None, fdb: dict | None = None) -> dict:
    """Loudness per bar between the bar lines `bar_t` (seconds in the recording): each stem's level and the song's energy."""
    # levels: each stem's loudness per bar, relative to the mix in that bar
    from stemcache import SR
    mix_db = _frame_db(m) if mix_db is None else mix_db
    fdb = fdb or {k: _frame_db(v) for k, v in st.items()}
    n_bars = len(bar_t) - 1
    mix_bar = [_span_db(mix_db, max(bar_t[i], 0), bar_t[i + 1], SR) for i in range(n_bars)]
    top = np.percentile(mix_bar, 98)
    # In a near-silent bar "vs the mix" would compare noise with noise, so the reference never
    # drops below 30 dB under the song's loud bars. (At 40 dB, 1f913's silent bar 1 showed an F1 hum
    # ~70 dB down on all ten pitched stems as if it were playing.)
    ref = [max(v, top - 30) for v in mix_bar]
    levels = {k: [round(_span_db(fdb[k], max(bar_t[i], 0), bar_t[i + 1], SR) - ref[i], 1)
                  for i in range(n_bars)] for k in st}
    energy = [int(np.clip(round(9 * 10 ** ((v - top) / 20)), 0, 9)) for v in mix_bar]
    return {"levels": levels, "energy": energy, "top": float(top)}


def build(audio: pathlib.Path, force: bool = False) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{audio.stem}.json"
    if f.exists() and not force:
        d = json.loads(f.read_text())
        if d.get("version") == VERSION:
            return d

    import brief
    import lyrics
    import structure
    from stemcache import SR, mix, stems_deformer

    st = stems_deformer(audio)
    m = mix(audio)
    n = min(len(m), *(len(v) for v in st.values()))
    m = m[:n]
    st = {k: v[:n] for k, v in st.items()}
    dur = n / SR

    a = brief.analyse(audio)
    g = brief.grid(a)
    drum_hits = _drums(st["drums"], SR)
    g, refit = refit_on_drums(g, drum_hits)
    n_bars = int(math.ceil((dur - g["phase"]) / g["bar_s"]))
    grid = {"bpm": round(g["bpm"], 3), "phase": round(g["phase"], 4), "spb": g["spb"],
            "bar_s": g["bar_s"], "beats_per_bar": 4, "n_bars": n_bars,
            "source": "constant-tempo fit (brief.py" + refit + "); 4/4 assumed; no tempo changes tracked"}

    mix_db = _frame_db(m)
    fdb = {k: _frame_db(v) for k, v in st.items()}
    lv = bar_levels(st, m, [g["phase"] + i * g["bar_s"] for i in range(n_bars + 1)], mix_db, fdb)
    levels, energy, top = lv["levels"], lv["energy"], lv["top"]

    stems_out: dict[str, dict] = {}
    stems_out["drums"] = {"kind": "drums", "fields": ["t", "piece", "vel"], "hits": drum_hits}
    stems_out["sfx"] = {"kind": "events", "fields": ["t", "vel"], "hits": _events(st["sfx"], SR)}
    tmp_dir = CACHE / "_tmp"
    tmp_dir.mkdir(exist_ok=True)
    pitched = _pitched_all({k: st[k] for k in PITCHED}, SR, tmp_dir, audio.stem)
    for k in PITCHED:
        notes = pitched[k]
        for nt in notes:
            nt.append(round(_span_db(fdb[k], nt[0], nt[0] + max(nt[1], 0.05), SR)
                            - max(_span_db(mix_db, nt[0], nt[0] + max(nt[1], 0.05), SR), top - 30), 1))
        stems_out[k] = {"kind": "pitched", "fields": ["t", "dur", "midi", "amp", "db"], "notes": notes}
    # sfx/drum hits get a level too, so leakage can be told apart there as well
    for k in ("drums", "sfx"):
        for h in stems_out[k]["hits"]:
            h.append(round(_span_db(fdb[k], h[0], h[0] + 0.1, SR)
                           - max(_span_db(mix_db, h[0], h[0] + 0.1, SR), top - 30), 1))
        stems_out[k]["fields"].append("db")

    ly = lyrics.load(audio.stem)
    ly_src = "cached whisper (Demucs vocal stem)"
    if ly is None:
        try:
            ly = lyrics.transcribe(audio)
            ly_src = "whisper (Demucs vocal stem), run now"
        except Exception as e:  # noqa: BLE001
            ly, ly_src = {"words": []}, f"none: {type(e).__name__}"
    words = [[w["t"], w["end"], w["word"]] for w in ly.get("words", [])]
    _attach_words(stems_out["vocals"]["notes"], words)
    stems_out["vocals"]["fields"].append("word")

    secs = structure.analyse(audio)["sections"]
    first: dict[str, int] = {}
    sections = []
    for s in secs:
        rep = first.get(s["label"])
        first.setdefault(s["label"], s["bar0"])
        sections.append({"label": s["label"], "bar0": s["bar0"], "bars": s["bars"],
                         "t0": s["t0"], "t1": s["t1"], "repeat_of_bar": rep})

    out = {"version": VERSION, "song": audio.stem, "audio": str(audio.relative_to(REPO)) if audio.is_relative_to(REPO) else audio.name,
           "dur": round(dur, 3), "grid": grid, "sections": sections, "energy": energy,
           "levels": levels, "stems": stems_out,
           "lyrics": {"source": ly_src, "words": words},
           "sources": {"stems": "DeFormer-M (12 stems)", "pitch": "basic-pitch on each DeFormer stem",
                       "drums": "per-band onsets on the DeFormer drum stem (songscore._drums)",
                       "sections": "structure.py (bar self-similarity)", "energy": "mix RMS per bar, 9 = 98th pct"}}
    f.write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
    return out


def load(spec: str, force: bool = False) -> dict:
    """The song score, with each pitched stem's dropped attacks filled in (`lead`: leadline.py)."""
    import fcntl
    audio = resolve_audio(spec)
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE / f".{audio.stem}.lock", "w") as lock:   # scoring takes minutes and 20 GB of GPU: one at a time, the rest read its result
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _load(audio, force)


def _load(audio: pathlib.Path, force: bool, by_hand: bool = True) -> dict:
    import handgrid
    import leadline
    sc = build(audio, force=force)
    d = leadline.fill(sc, audio, CACHE, force=force)
    for k, v in d["fill"].items():
        sc["stems"][k]["lead"] = v
    sc["heard"] = d["heard"]
    sc["grid"]["phase"] = round(sc["grid"]["phase"] + d["phase_fix"], 4)      # the fit runs 16-30 ms early
    import tempomap
    sc = tempomap.retime(sc, audio, CACHE)
    _seat_beat(sc)
    hand = handgrid.read(sc["song"], CACHE) if by_hand else None
    return handgrid.apply(sc, hand) if hand else sc


def _keeps_time(sc: dict) -> tuple[str, float] | None:
    """The pitched stem whose attacks sit best on the 8ths, if at least half of them do (a quarter would by chance).
    1fccd: the piano 70 % at the right tempo; 47764, a wrong grid: no stem above 32 %."""
    g, best = sc["grid"], None
    for k, v in sc["stems"].items():
        t = np.array([n[0] for n in v.get("notes", [])]) if k != "drums" else np.array([])
        if len(t) < 100:
            continue
        b = np.histogram(((t - g["phase"]) / (g["spb"] / 2)) % 1, 8, (0, 1))[0]
        on = float(max(b[i] + b[i - 1] for i in range(8)) / len(t))           # two neighbouring eighths of an 8th: a constant lag is allowed
        if best is None or on > best[1]:
            best = (k, on)
    return best if best and best[1] >= .5 else None


def _seat_beat(sc: dict) -> None:
    """Kick and snare tell which 16th is the beat. The tempo fit can land a 16th off (25532: 88 % of them on x.1), and
    then every address reads wrong. Moved when 60 % or more agree on another 16th; when nothing dominates, say so."""
    g = sc["grid"]
    hits = [h[0] for h in sc["stems"].get("drums", {}).get("hits", []) if h[1] in ("kick", "snare")]
    if len(hits) < 100:
        return
    slot = g["spb"] / 4
    share = [0.0] * 4
    for t in hits:
        share[round((t - g["phase"]) / slot) % 4] += 1 / len(hits)
    k = max(range(4), key=lambda i: share[i])
    if k and share[k] >= .6:
        g["phase"] = round(g["phase"] + (k if k < 3 else -1) * slot, 4)
        g["source"] += f"; beat moved by {k if k < 3 else -1} 16th ({share[k]:.0%} of kicks and snares were there)"
    elif share[0] < .35:
        where = "16ths of the beat: " + " ".join(f"{x:.0%}" for x in share)
        t = np.array(hits)
        fits = max(np.mean([abs(np.exp(2j * np.pi * w / cell).mean()) for i in range(0, len(t) - 23, 24) for w in [t[i:i + 24]]])
                   for cell in (slot, slot / 2, slot * 2 / 3))       # 16ths, 32nds (a fast song read at half tempo), triplets
        if fits > .6:                                    # the drums keep to the 16ths, only not to the beat: syncopated playing
            g["source"] += (f"; the tempo fits (the drums keep to its cells), but only {share[0]:.0%} of kicks and snares are on the beat ({where}): "
                            "is x.1.0 really where you would tap? See --grid try")
        elif keeper := _keeps_time(sc):                  # an orchestra's percussion is transcribed loosely; ask the others
            g["source"] += (f"; the tempo fits: the {keeper[0]} keeps to its 8ths ({keeper[1]:.0%} of attacks). The drums are read loosely here "
                            f"({where}), so take rhythms from the {keeper[0]}")
        else:
            g["source"] += f"; THE GRID IS WRONG: kicks and snares are nowhere near its 16ths ({where}). Do not map on these addresses"


def spotlight(sc: dict, bar: int) -> str:
    """Who the ear follows in this bar (A-weighted levels): the leading melody stems, and SOLO when one stem is
    9 dB or more over all others. Loudness alone hides a solo: when the drums stop, the bar's level falls and a
    shred reads as a rest."""
    lv = sorted(((v[bar - 1], k) for k, v in sc["heard"].items()), reverse=True)
    if lv[0][0] < -45:
        return "near silence"
    t0 = bar_start(sc, bar)
    t1 = t0 + sc["grid"]["bar_s"]

    def attacks(k):
        st = sc["stems"][k]
        x = sorted(q[0] for q in _in_bar(st.get("notes") or st.get("hits") or [], t0, t1) + _in_bar(st.get("lead", []), t0, t1))
        return sum(1 for i, q in enumerate(x) if i == 0 or q - x[i - 1] > 0.03)
    raw = {k: sc["levels"][k][bar - 1] for k in ORDER}      # and in raw level: a voice over a full band is no solo
    if lv[0][0] - lv[1][0] >= 9 and all(raw[lv[0][1]] - v >= 9 for k, v in raw.items() if k != lv[0][1]):
        return f"★ {SHORT[lv[0][1]]} SOLO ({attacks(lv[0][1])} attacks)"
    mel = [(v, k) for v, k in lv if k not in ("drums", "bass", "sfx")]
    lead = [f"{SHORT[k]} {v:.0f} ({attacks(k)})" for v, k in mel if v > mel[0][0] - 6][:3]
    return f"lead: {', '.join(lead)} | drums {sc['heard']['drums'][bar - 1]:.0f}"


# ───────────────────────────────────────────────────────────── reading
NOTE = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def name(midi: int) -> str:
    return f"{NOTE[midi % 12]}{midi // 12 - 1}"


def bar_start(sc: dict, bar: int) -> float:
    g = sc["grid"]
    return g["phase"] + (bar - 1) * g["bar_s"]


def bar_of(sc: dict, t: float) -> int:
    g = sc["grid"]
    return int(math.floor((t - g["phase"]) / g["bar_s"])) + 1


def section_at(sc: dict, bar: int) -> dict | None:
    for s in sc["sections"]:
        if s["bar0"] <= bar < s["bar0"] + s["bars"]:
            return s
    return None


def _mmss(t: float) -> str:
    t = max(t, 0.0)
    return f"{int(t // 60)}:{t % 60:04.1f}"


def _cells_pitched(notes: list, t0: float, cell: float, n: int, w: int) -> tuple[list[str], int]:
    out = ["·"] * n
    held = [False] * n
    starts: dict[int, list] = {}
    carried = None                       # a note that started before this bar and still sounds at its start
    for nt in notes:
        if nt[0] < t0 - cell / 2 < nt[0] + nt[1] - cell / 2 and (carried is None or nt[3] > carried[3]):
            carried = nt
        t, d = nt[0], nt[1]
        if t + d < t0 or t >= t0 + n * cell:
            continue
        i0 = int(math.floor((t - t0) / cell + 0.5))
        i1 = int(math.floor((t + d - t0) / cell + 0.5))
        if 0 <= i0 < n:
            starts.setdefault(i0, []).append(nt)
        for i in range(max(i0 + 1, 0), min(i1, n)):
            held[i] = True
    n_on = 0
    for i in range(n):
        if i in starts:
            ns = starts[i]
            n_on += len(ns)
            best = max(ns, key=lambda x: x[3])
            s = name(best[2])
            if len(ns) > 1:
                s += f"+{len(ns) - 1}"
            out[i] = s
        elif held[i]:
            out[i] = "─"
    if carried is not None and out[0] in ("─", "·"):
        out[0] = "~" + name(carried[2])
    return [c[:w - 1].ljust(w) for c in out], n_on


def _cells_drums(hits: list, t0: float, cell: float, n: int, w: int) -> list[str]:
    sym = {"kick": "K", "snare": "S", "hat": "H", "crash": "C"}
    out = [""] * n
    for h in hits:
        i = int(math.floor((h[0] - t0) / cell + 0.5))
        if 0 <= i < n:
            c = sym.get(h[1], "?")
            c = c if h[2] >= 0.5 else c.lower()
            if c not in out[i]:
                out[i] += c
    return [(c or "·")[:w - 1].ljust(w) for c in out]


def _cells_events(hits: list, t0: float, cell: float, n: int, w: int) -> list[str]:
    out = ["·"] * n
    for h in hits:
        i = int(math.floor((h[0] - t0) / cell + 0.5))
        if 0 <= i < n:
            out[i] = "X" if h[1] >= 0.5 else "x"
    return [c.ljust(w) for c in out]


def _cells_words(notes: list, t0: float, cell: float, n: int, w: int) -> str:
    line = [" "] * (n * w + 24)
    for nt in notes:
        if not nt[5] or nt[5] == "~":
            continue
        i = int(math.floor((nt[0] - t0) / cell + 0.5))
        if 0 <= i < n:
            pos = i * w
            while pos < len(line) and line[pos] != " ":
                pos += 1
            for j, ch in enumerate(nt[5]):
                if pos + j < len(line):
                    line[pos + j] = ch
            if pos + len(nt[5]) < len(line):
                line[pos + len(nt[5])] = " "
    return "".join(line).rstrip()


def _in_bar(items: list, t0: float, t1: float) -> list:
    return [x for x in items if t0 - 0.045 <= x[0] < t1 - 0.045]      # detectors run ~20 ms early


def _bleed_of(sc: dict, k: str, ns: list, lv: dict, t0: float, t1: float) -> str | None:
    """The louder stem this bar's notes copy (same pitch class, onset within 60 ms), if most of them do.

    Separation leaks a loud part into quieter stems, and basic-pitch transcribes the leak. A fact to weigh,
    not a verdict: two instruments can also really double a line."""
    if len(ns) < 2:
        return None
    for o in ORDER:
        if o == k or sc["stems"][o]["kind"] != "pitched" or lv[o] <= lv[k]:
            continue
        on = _in_bar(sc["stems"][o]["notes"], t0, t1)
        hit = sum(any(abs(x[0] - y[0]) < 0.06 and x[2] % 12 == y[2] % 12 for y in on) for x in ns)
        if hit >= 0.6 * len(ns):
            return o
    return None


def bars_text(sc: dict, b0: int, b1: int, sub: int = 4, faint_db: float = FAINT_DB,
              extra_rows=None, legend: bool = True) -> str:
    """Bars b0..b1 (1-indexed, inclusive): one row per audible instrument, `sub` cells per beat.

    `extra_rows(bar, t0, cell, n, w) -> list[str]` adds rows under the song's (the map session draws the
    map there, on the same cells)."""
    g = sc["grid"]
    bpb = g["beats_per_bar"]
    n = bpb * sub
    cell = g["spb"] / sub
    w = 6
    lines = []
    head = "".join((str(b + 1) if i % sub == 0 else ".").ljust(w) for b in range(bpb) for i in range(sub))
    for bar in range(b0, b1 + 1):
        if bar < 1 or bar > g["n_bars"]:
            continue
        t0 = bar_start(sc, bar)
        t1 = t0 + g["bar_s"]
        s = section_at(sc, bar)
        sec = ""
        if s:
            k = bar - s["bar0"] + 1
            sec = f"section {s['label']} bar {k}/{s['bars']}"
            sec += f", repeats the {s['label']} from bar {s['repeat_of_bar']}" if s["repeat_of_bar"] else ", first time"
        lv = {k: sc["levels"][k][bar - 1] for k in ORDER}
        lines.append(f"── bar {bar} · {_mmss(t0)} · {sec} · loudness {sc['energy'][bar - 1]}/9 · {spotlight(sc, bar)} "
                     + "─" * 4)
        lines.append(f"{'':11s}{head}")
        faint = []
        for k in ORDER:
            st = sc["stems"][k]
            if lv[k] < faint_db:
                items = st.get("notes") or st.get("hits") or []
                if _in_bar(items, t0, t1):
                    faint.append(f"{SHORT[k]} {lv[k]:.0f}")
                continue
            if st["kind"] == "drums":
                cells = _cells_drums(_in_bar(st["hits"], t0, t1), t0, cell, n, w)
                extra = ""
            elif st["kind"] == "events":
                cells = _cells_events(_in_bar(st["hits"], t0, t1), t0, cell, n, w)
                extra = ""
            else:
                cells, n_on = _cells_pitched(st["notes"], t0, cell, n, w)
                fills: dict[int, list] = {}
                for x in _in_bar(st.get("lead", []), t0, t1):
                    fills.setdefault(min(max(int(math.floor((x[0] - t0) / cell + 0.5)), 0), n - 1), []).append(x)
                for i, xs in fills.items():
                    if cells[i].strip() in ("·", "─"):
                        cells[i] = ("'" + name(max(xs, key=lambda x: x[2])[1]) + (f"x{len(xs)}" if len(xs) > 1 else ""))[:w - 1].ljust(w)
                ns = _in_bar(st["notes"], t0, t1)
                extra = ""
                if ns:
                    lo, hi = min(x[2] for x in ns), max(x[2] for x in ns)
                    extra = f"  {name(lo)}–{name(hi)}" if lo != hi else f"  {name(lo)}"
                    b = _bleed_of(sc, k, ns, lv, t0, t1)
                    if b:
                        extra += f"  ≈{SHORT[b]}? (same notes as the louder {SHORT[b]}: bleed or a real double)"
            row = "".join(cells).rstrip()
            if set(row.replace(" ", "")) <= {"·"}:
                faint.append(f"{SHORT[k]} {lv[k]:.0f} (no onsets)")
                continue
            lines.append(f"{SHORT[k]:7s}{lv[k]:+3.0f} {row}{extra}")
            if k == "vocals":
                wl = _cells_words(st["notes"], t0, cell, n, w)
                if wl.strip():
                    lines.append(f"{'  words':11s}{wl}")
        if faint:
            lines.append(f"{'':11s}faint (dB vs mix): " + ", ".join(faint))
        if extra_rows is not None:
            lines.extend(extra_rows(bar, t0, cell, n, w))
    if not legend:
        return "\n".join(lines)
    lines.append("")
    lines.append("# cells: drums K kick S snare H hat C crash (lower case = soft) · pitched: note at onset, "
                 "'X an attack the transcriber missed (pitch rough; x2 = two in the cell) · ─ held, ~X held over from the bar before, +n = n more notes start with it · sfx X/x · the number after the name = level vs the mix (dB)")
    return "\n".join(lines)


def overview_text(sc: dict, faint_db: float = FAINT_DB) -> str:
    """One row per bar: section, energy, and which instruments play (level vs mix, dB)."""
    g = sc["grid"]
    lines = [f"# {sc['song']} · {g['bpm']:.2f} BPM · {g['n_bars']} bars of 4/4 · downbeat at {g['phase']:+.3f}s "
             f"· {_mmss(sc['dur'])}",
             f"# grid: {g['source']}",
             "# sections: " + " ".join(f"{s['label']}@{s['bar0']}" for s in sc["sections"]),
             f"{'bar':>4} {'time':>6} {'sec':4} E  instruments louder than {faint_db:.0f} dB vs mix (level)"]
    prev = None
    for bar in range(1, g["n_bars"] + 1):
        s = section_at(sc, bar)
        lab = (s["label"] + ("*" if s["repeat_of_bar"] else "")) if s else ""
        if s and s["bar0"] == bar and prev is not None:
            lines.append("")
        prev = bar
        on = [(k, sc["levels"][k][bar - 1]) for k in ORDER if sc["levels"][k][bar - 1] >= faint_db]
        lines.append(f"{bar:4d} {_mmss(bar_start(sc, bar)):>6} {lab:4} {sc['energy'][bar - 1]}  "
                     + "  ".join(f"{SHORT[k]} {v:.0f}" for k, v in on))
    lines.append("\n# * = this section repeats an earlier one with the same letter. Zoom with --bars a-b.")
    return "\n".join(lines)


def describe_text(sc: dict) -> str:
    """Whole-song facts per instrument: how much it plays, its range, where it is loudest."""
    out = []
    for k in ORDER:
        st = sc["stems"][k]
        lv = np.array(sc["levels"][k])
        loud = np.where(lv >= FAINT_DB)[0] + 1
        span = f"bars {loud[0]}–{loud[-1]} ({len(loud)} bars audible)" if len(loud) else "never above faint"
        if st["kind"] == "pitched":
            ns = [x for x in st["notes"] if x[4] >= FAINT_DB]
            rng = f"{name(min(x[2] for x in ns))}–{name(max(x[2] for x in ns))}" if ns else "-"
            out.append(f"{SHORT[k]:8s} {len(ns):5d} notes  range {rng:9s} {span}")
        else:
            hs = [x for x in st["hits"] if x[-1] >= FAINT_DB]
            extra = ""
            if st["kind"] == "drums":
                from collections import Counter
                c = Counter(x[1] for x in hs)
                extra = " ".join(f"{p} {c[p]}" for p in ("kick", "snare", "hat", "crash"))
            out.append(f"{SHORT[k]:8s} {len(hs):5d} hits   {extra:30s} {span}")
    return "\n".join(out)


# ───────────────────────────────────────────────────────────── arrays
def to_arrays(sc: dict, sub: int = 4) -> dict[str, np.ndarray]:
    """The score on a lattice of `sub` cells per beat, from bar 1.

    t[T] bar[T] beat[T] section[T] (letter) energy[T]
    <stem>_midi[T]  top-salience pitch starting in the cell (0 = none)  · <stem>_hold[T] 1 while a note sounds
    <stem>_amp[T]   its salience · <stem>_db[T] its level vs the mix
    drums[T,4]      kick/snare/hat/crash velocity · sfx[T] strength · word[T] lyric word starting here
    levels[B,12] + stem_names: each stem per bar, dB vs mix
    """
    g = sc["grid"]
    cell = g["spb"] / sub
    T = g["n_bars"] * g["beats_per_bar"] * sub
    t = g["phase"] + np.arange(T) * cell
    idx = lambda x: int(math.floor((x - g["phase"]) / cell + 0.5))  # noqa: E731
    A = {"t": t, "bar": np.arange(T) // (g["beats_per_bar"] * sub) + 1,
         "beat": (np.arange(T) / sub) % g["beats_per_bar"] + 1}
    A["section"] = np.array([(section_at(sc, int(b)) or {"label": ""})["label"] for b in A["bar"]])
    A["energy"] = np.array(sc["energy"])[A["bar"] - 1]
    for k in PITCHED:
        mid, hold, amp, db = np.zeros(T, int), np.zeros(T, np.int8), np.zeros(T), np.full(T, -99.0)
        for nt in sc["stems"][k]["notes"]:
            i = idx(nt[0])
            j = idx(nt[0] + nt[1])
            if 0 <= i < T and nt[3] > amp[i]:
                mid[i], amp[i], db[i] = nt[2], nt[3], nt[4]
            hold[max(i, 0):min(max(j, i + 1), T)] = 1
        A[f"{k}_midi"], A[f"{k}_hold"], A[f"{k}_amp"], A[f"{k}_db"] = mid, hold, amp, db
    D = np.zeros((T, 4))
    pcs = {"kick": 0, "snare": 1, "hat": 2, "crash": 3}
    for h in sc["stems"]["drums"]["hits"]:
        i = idx(h[0])
        if 0 <= i < T:
            D[i, pcs.get(h[1], 1)] = max(D[i, pcs.get(h[1], 1)], h[2])
    A["drums"] = D
    A["drum_names"] = np.array(list(pcs))
    S = np.zeros(T)
    for h in sc["stems"]["sfx"]["hits"]:
        i = idx(h[0])
        if 0 <= i < T:
            S[i] = max(S[i], h[1])
    A["sfx"] = S
    W = np.array([""] * T, dtype=object)
    for nt in sc["stems"]["vocals"]["notes"]:
        i = idx(nt[0])
        if 0 <= i < T and nt[5] and nt[5] != "~":
            W[i] = nt[5]
    A["word"] = W.astype(str)
    A["levels"] = np.array([sc["levels"][k] for k in ORDER]).T
    A["stem_names"] = np.array(ORDER)
    return A


# ───────────────────────────────────────────────────────────── hearing (for the user)
def listen(audio: pathlib.Path, sc: dict, stem: str, b0: int, b1: int) -> pathlib.Path:
    """Write one stem (or `mix`) for bars b0..b1 to outputs/listen/ as 22 kHz mono WAV."""
    import soundfile as sf
    from stemcache import SR, mix, stems_deformer
    y = mix(audio) if stem == "mix" else stems_deformer(audio)[stem]
    import tempomap
    w = sc["grid"].get("warp") or []                    # the recording's own time
    t0, t1 = (float(tempomap.to_real(w, x)) for x in (max(bar_start(sc, b0), 0), bar_start(sc, b1 + 1)))
    LISTEN.mkdir(parents=True, exist_ok=True)
    p = LISTEN / f"{audio.stem}_{stem}_bars{b0}-{b1}.wav"
    sf.write(str(p), y[int(t0 * SR):int(t1 * SR)], SR)
    return p


def _range(spec: str) -> tuple[int, int]:
    a, _, b = spec.partition("-")
    return int(a), int(b or a)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("song", help="song id in data/eval_songset (1f767), a name in data/test_songs, or a path")
    ap.add_argument("--bars", help="bar range, e.g. 33-36")
    ap.add_argument("--sub", type=int, default=4, help="cells per beat: 4 = 1/16, 3 = triplets, 2 = 1/8")
    ap.add_argument("--describe", action="store_true", help="whole-song facts per instrument")
    ap.add_argument("--listen", metavar="STEM", help="write a clip of one stem (or 'mix') for --bars")
    ap.add_argument("--npz", type=pathlib.Path, help="write the arrays")
    ap.add_argument("--force", action="store_true", help="rebuild the cached score")
    ap.add_argument("--grid", metavar="try|auto|BPM@SECONDS", help="put the song on the beat you would tap (handgrid.py)")
    a = ap.parse_args(argv)
    audio = resolve_audio(a.song)
    if a.grid:
        import handgrid
        fitted = _load(audio, False, by_hand=False)
        print(handgrid.try_text(fitted) if a.grid == "try" else handgrid.choose(fitted, audio, CACHE, a.grid))
        return 0
    sc = load(str(audio), force=a.force)
    if a.listen:
        if not a.bars:
            ap.error("--listen needs --bars")
        print(listen(audio, sc, a.listen, *_range(a.bars)))
        return 0
    if a.npz:
        np.savez_compressed(a.npz, **to_arrays(sc, a.sub))
        print(f"# wrote {a.npz}")
    if a.describe:
        print(describe_text(sc))
    if a.bars:
        print(bars_text(sc, *_range(a.bars), sub=a.sub))
    elif not (a.describe or a.npz):
        print(overview_text(sc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
