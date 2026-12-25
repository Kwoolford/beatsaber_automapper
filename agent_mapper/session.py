#!/usr/bin/env python
"""THE MAP SESSION — build a Beat Saber map by hand, in the song's own bars (docs/TOOLKIT_PLAN.md v0.2).

One session = one song + one difficulty: `outputs/sessions/<song>-<Difficulty>/` holding the working map
(`map.zip`, playable as is), `plan.md` (the agent's own plan), `history.jsonl` (every step: ops, why,
facts it introduced or cleared) and `snap/` (undo).

**Addresses are the song score's** (`songscore.py`): `bar.beat.sub` = bar from 1, beat 1-4, sub 0-3 in
16ths (`33.2.1`); other divisions with `/n`: `33.2.1/3` is the second triplet of beat 2, `33.2.3/8` a
32nd. The map's beat 0 is t = 0 s, so the song's downbeat phase is folded in: bar 33 here is bar 33 in
`songscore.py --bars 33`. Cells `x,y` (x 0-3 left→right, y 0-2 bottom→top). Cuts `↑↓←→↖↗↙↘•` or
`U D L R UL UR DL DR X`. Hands `L` `R`.

**Tools inform, never veto (plan principle 1).** Every op is applied. What it changes in the facts
(a parity break, a fast same-hand swing (under 150 ms and not a plain
reversal, or under 90 ms), a note inside a wall, two notes in one cell) is reported
beside it; acting on that is the mapper's choice.

    session.py new 1fa93 --diff Expert                 # empty map on the song's grid
    session.py 1fa93-Expert do "note 33.1.0 R 2,0 ↓" "note 33.1.2 L 1,0 ↓" --why "kick + hat"
    session.py 1fa93-Expert do --file seg3.txt --why "chorus 1, hands follow the keys line"
    session.py 1fa93-Expert view 33-36                 # the song's rows with the map on the same cells
    session.py 1fa93-Expert hear [33-36]               # FIRST, and after every edit: the song's voices and roles, and which sound each cut plays (hear.py)
    session.py 1fa93-Expert stats                      # notes, NPS by section, swing shape, facts
    session.py 1fa93-Expert check [33-36]              # everything worth a second look, one page, with addresses (check.py)
    session.py 1fa93-Expert missing                    # figures most top maps share and this one hardly uses (missing.py)
    session.py 1fa93-Expert@112 view 33-36             # the map as it stood after step 112, read only (any view, any critic packet)
    session.py some_map.zip view 33-36 --diff Expert   # any map, or an installed map's folder: every reading view (hardest difficulty if none is named)
    session.py 1fa93-Expert undo | history | plan [--set TEXT | --add TEXT]
    session.py 1fa93-Expert preview 33                 # a 3D preview page from bar 33, with the song
    session.py 1fa93-Expert sheet 33-36                # a PNG of the player's view, one still per beat
    session.py 1fa93-Expert motion 33-36               # where both sabers travel BETWEEN the notes: a still on every eighth, with trails
    session.py 1fa93-Expert arms 33-38                 # each hand's path as a picture, wrist rolls in red (armpath.py)
    session.py 1fa93-Expert next 33.1.0 R              # where that hand is, and what top mappers cut from there (strokes.py)
    session.py 1fa93-Expert shape 33-40                # your variety, crossing, arcs against human passages of that length
    session.py 1fa93-Expert rhythm                     # each bar's rhythm per hand and which earlier bar it repeats
    session.py 1fa93-Expert travel [17-24]             # how fast each hand must move between cuts, and where the hands meet
    session.py 1fa93-Expert figures [17-24]            # which riffs come back with the same shape, and where the map rests
    session.py 1fa93-Expert hands [17-24]              # which hand plays which sound, and lines passed back and forth without a reason
    session.py 1fa93-Expert pushes [17-24]             # melody notes that land a 16th early and ring over the beat, and what the map does there
    session.py 1fa93-Expert lights 33-36|texture        # your light show on the song's grid (lightview.py reads human ones)
    session.py 1fa93-Expert intent 33-38               # what each note plays; prominent sounds with no note (intent.py)
    session.py 1fa93-Expert stage --palette synthwave --lights club --env BigMirrorEnvironment   (stage.py)
    session.py 1fa93-Expert pace [17-24]               # the whole map, one line per bar: do its peaks and valleys follow the song?
    session.py 1fa93-Expert export [--install]
    session.py mapset 1fa93-Easy 1fa93-Expert ... [--install]   # one song folder holding every difficulty

Ops (one per line in a file; `#` comments):
    note A H x,y CUT [SOUND]   a note, and the sound it plays (e.gtr kick vocals … free)   del A [H]   remove a hand's note (or both)
    33.1.0 L10↓ R20↓ kick      the same, compact: every hand at that moment on one line, one sound
    33.1.0 R20+21↓ snare       a stack: two blocks, one swing. An accent for one arm (M66); same as `stack A H x,y` on a note
    name A [H] SOUND           say what a note plays, cut unchanged (one address at a time)
    cut A H CUT                change its cut            cell A H x,y     move it to another cell
    move A H A2 [x,y] [CUT]    move it in time
    bomb A x,y                 a bomb                    unbomb A [x,y]
    wall A0 A1 x [w] [full|crouch|y,h]     an obstacle from A0 to A1 (default full height, width 1)
    wall A 16ms x [..]         a thin wall: a flash beside the player, on a hit (M67)
    walls A0 A1 x [every N]    a roll of thin high walls from A0 up to A1 in lane x, N a 16th (default 2 = 32nds): a drum roll you can see
    unwall A [A1]              remove walls starting at A (or from A up to A1)
    arc A H A2 [mid]           an arc between this hand's notes at A and A2 (mid = control 0-1, default 1)
    unarc A H                  remove the arc that starts at A, keep both notes (retyping a note keeps its arc)
    chain A H x,y [A2] [links]  a burst from this hand's note at A to tail cell x,y, along the cut (default 18 ms, 5 links; M57)
    copy a-b c [mirror]        copy bars a..b onto bars c.. (replacing what is there), optionally mirrored
    restore a-b N              bring bars a..b back as they stood after step N (a rewrite that lost); lights stay as they are now
    blank a-b [H]              take out the notes and arcs of bars a..b (or one hand's), keep the lights: then retype them
    clear a-b                  empty bars a..b            mirror a-b      swap hands + left/right in place
    light A GROUP VALUE [f]    a light event (GROUP back ring left right center spin zoom lspeed rspeed;
                               VALUE off | onL onR flashL flashR fadeL fadeR | a number for speeds)
    @A GROUPS VALUES [>n] [cutN]   lights, compact: groups `ring+left` together, `ring,center,left` one after another (every n 16ths,
                               default 1); values o F f t x + L R W, `.6` = brightness, cycling; cutN = off N 16ths later. `all` = all five;
                               b g l r c = back ring left right center.
                               `@65.3.0 ring,center,left,right fL cut` a chase; `@57,59-61:2.0 back fR cut2` one cue in several bars
    @A spin | zoom | spin+zoom | speed N     rings and both lasers' speed
    boost A on|off             boost colours           lights clear a-b   remove light events in bars a..b
    unlight A [GROUP]          remove the light events at A (or only that group's)
    lights copy a-b c          copy bars a..b's light events onto bars c.. (replacing what is there)
"""

from __future__ import annotations

import argparse
import datetime as _dt
import collections
import json
import re
import math
import pathlib
import shlex
import shutil
import tempfile
import sys
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import mapedit as ME  # noqa: E402
import songscore as SS  # noqa: E402
import tempomap as TM  # noqa: E402

SESSIONS = REPO / "outputs" / "sessions"
KINDS = ("colorNotes", "bombNotes", "obstacles", "sliders", "burstSliders")
FACT_LABEL = {"parity": "parity break", "gap": "fast same-hand swing (< 150 ms and not a plain reversal, or < 90 ms)", "wall": "note inside a wall",
              "cell": "two notes in one cell"}


class OpError(Exception):
    pass


READS = ("view", "hear", "check", "returns", "intent", "texture", "pace", "rhythm", "shape", "travel", "figures", "hands", "pushes", "arms", "motion")


def now_est() -> str:
    from zoneinfo import ZoneInfo
    return _dt.datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S %Z")


# ───────────────────────────────────────────────────────────── the session
class Session:
    def __init__(self, sid: str):
        sid, _, step = sid.partition("@")
        self.id = sid
        self.dir = SESSIONS / sid
        if not (self.dir / "meta.json").exists():
            raise OpError(f"no session {sid!r} (make one: session.py new <song> --diff Expert)")
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.zip = self.dir / "map.zip"
        self.spb = 60.0 / self.meta["bpm"]
        self.off = self.meta["phase"] / self.spb          # map beat of bar 1 beat 1
        self._sc = None
        self.step = int(step) if step else None           # "ID@114": the map as it stood after step 114, read only
        if self.step is not None:
            self.zip = self._old_zip(self.step)

    def _old_zip(self, step: int) -> pathlib.Path:
        """A temporary copy of the map after `step`: each later step stored the map it started from."""
        h = self._hist()
        if not any(r["n"] == step for r in h):
            raise OpError(f"{self.id} has no step {step} (see history)")
        later = next((r for r in h if r["n"] > step and (r.get("snap") or "undoes" in r)), None)
        if later is not None and "undoes" in later:
            raise OpError(f"step {step} was undone by step {later['n']}; name a step after it")
        self._tmp = tempfile.TemporaryDirectory(prefix="mapstep_")
        out = pathlib.Path(self._tmp.name) / "map.zip"
        shutil.copy(self.dir / "map.zip", out)
        if later is not None:
            m = ME.Map(out)
            m.dat = json.loads((self.dir / "snap" / f"{later['snap']:05d}.json").read_text())
            m.write()
        return out

    @property
    def score(self) -> dict:
        if self._sc is None:
            self._sc = SS.load(self.meta["song"])
        return self._sc

    def swings(self) -> list[dict]:
        """Every swing with its arm path (BeatLeader's analyzer), in the score's beats."""
        import armpath
        return armpath.swings(self.zip)

    def map(self) -> ME.Map:
        return ME.Map(self.zip)

    # addresses ↔ map beats
    def beat(self, addr: str) -> float:
        a, _, div = addr.partition("/")
        parts = a.split(".")
        try:
            bar = int(parts[0])
            bt = int(parts[1]) if len(parts) > 1 else 1
            sub = float(parts[2]) if len(parts) > 2 else 0.0
            d = int(div) if div else 4
        except ValueError:
            raise OpError(f"address must be bar.beat.sub (e.g. 33.2.1 or 33.2.1/3), got {addr!r}")
        if not (1 <= bt <= 4) or sub < 0 or sub >= d:
            raise OpError(f"address {addr!r}: beat 1-4, sub 0-{d - 1}")
        b = self.off + (bar - 1) * 4 + (bt - 1) + sub / d
        if b < 0:
            raise OpError(f"{addr} is before the song starts")
        return round(b, 4)

    def addr(self, b: float) -> str:
        rel = b - self.off
        q = round(rel * 48) / 48                 # beats arrive rounded (3 dp); snap to the finest grid
        if abs(rel - q) < 3e-3:
            rel = q
        bar = int(math.floor(rel / 4 + 1e-6))
        within = rel - bar * 4
        bt = int(math.floor(within + 1e-6))
        frac = within - bt
        for d in (4, 3, 8, 6, 12, 16):
            k = frac * d
            if abs(k - round(k)) < 2e-3:
                k = int(round(k)) % d
                return f"{bar + 1}.{bt + 1}.{k}" + ("" if d == 4 else f"/{d}")
        return f"{bar + 1}.{bt + 1}+{frac:.3f}"

    def bar_range(self, spec: str) -> tuple[int, int]:
        a, _, b = spec.partition("-")
        return int(a), int(b or a)

    def bar_beats(self, b0: int, b1: int) -> tuple[float, float]:
        return self.off + (b0 - 1) * 4, self.off + b1 * 4

    # history
    def _hist(self) -> list[dict]:
        f = self.dir / "history.jsonl"
        return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []

    def _append(self, rec: dict) -> None:
        with (self.dir / "history.jsonl").open("a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def song_names(stem: str) -> tuple[str, str]:
    """(title, artist) from the corpus's own Info.dat for this song id, else (the file name, "")."""
    z = REPO / "data" / "raw" / f"{stem}.zip"
    if z.exists():
        try:
            with zipfile.ZipFile(z) as zf:
                n = next(x for x in zf.namelist() if x.lower().endswith("info.dat"))
                i = json.loads(zf.read(n).decode("utf-8-sig"))
            return i.get("_songName") or stem, i.get("_songAuthorName") or ""
        except Exception:  # noqa: BLE001
            pass
    if " - " in stem:                                     # "Title - Artist" file names
        a, b = stem.rsplit(" - ", 1)
        return a.strip(), b.strip()
    return stem, ""


def new(song: str, diff: str = "Expert", name: str | None = None, force: bool = False) -> Session:
    from beatsaber_automapper.generation.export import build_info_dat
    audio = SS.resolve_audio(song)
    sc = SS.load(str(audio))
    sid = name or f"{audio.stem.replace(' ', '_')}-{diff}"
    d = SESSIONS / sid
    if d.exists() and not force:
        raise OpError(f"session {sid} exists (open it, or new --force to start over)")
    if d.exists():
        shutil.rmtree(d)
    (d / "snap").mkdir(parents=True)
    g = sc["grid"]
    title, artist = song_names(audio.stem)
    info = build_info_dat(song_name=title, song_author=artist, bpm=g["bpm"], difficulties=[diff],
                          chroma=False)
    info["_levelAuthorName"] = "agent (beatsaber_automapper toolkit)"
    warp = g.get("warp") or []                            # a live band: the map carries its real tempo (tempomap.py)
    dat = {"version": "3.3.0", "bpmEvents": TM.bpm_events(warp, g["bpm"]), "rotationEvents": [], "colorNotes": [], "bombNotes": [],
           "obstacles": [], "sliders": [], "burstSliders": [], "waypoints": [], "basicBeatmapEvents": [],
           "colorBoostBeatmapEvents": [], "lightColorEventBoxGroups": [], "lightRotationEventBoxGroups": [],
           "lightTranslationEventBoxGroups": [], "basicEventTypesWithKeywords": {}, "useNormalEventsAsCompatibleEvents": True}
    ogg = d / "song.ogg"
    if audio.suffix.lower() in (".ogg", ".egg"):
        shutil.copy(audio, ogg)
    else:
        from beatsaber_automapper.data.audio import convert_to_ogg
        convert_to_ogg(audio, ogg)
    with zipfile.ZipFile(d / "map.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Info.dat", json.dumps(info, indent=2))
        zf.writestr(f"{diff}Standard.dat", json.dumps(dat))
        zf.write(ogg, "song.ogg")
    meta = {"song": song, "audio": sc["audio"], "difficulty": diff, "bpm": g["bpm"], "phase": g["phase"],
            "njs": info["_difficultyBeatmapSets"][0]["_difficultyBeatmaps"][0]["_noteJumpMovementSpeed"],
            "offset": info["_difficultyBeatmapSets"][0]["_difficultyBeatmaps"][0]["_noteJumpStartBeatOffset"],
            "created": now_est(), **({"warp": warp} if warp else {})}
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    (d / "plan.md").write_text(f"# Plan: {audio.stem}, {diff}\n\n(the mapper writes its vision here)\n")
    s = Session(sid)
    s._append({"n": 0, "t": now_est(), "ops": [f"new {song} --diff {diff}"], "why": "session created"})
    return s


# ───────────────────────────────────────────────────────────── ops
def _find(m: ME.Map, b: float, c: int) -> dict:
    n = m.find(b, c)
    if n is None:
        raise OpError(f"no {'LR'[c]} note there")
    return n


WAY = {0: (0, 1), 1: (0, -1), 2: (-1, 0), 3: (1, 0), 4: (-1, 1), 5: (1, 1), 6: (-1, -1), 7: (1, -1)}


def _blocks(m: ME.Map, b: float, c: int) -> list[dict]:
    """Every block one hand cuts at this moment: one, or a stack taken in one swing."""
    return [n for n in m.at(b) if n["c"] == c]


def _recell(stack: list[dict], first: dict, cell: tuple[int, int]) -> None:
    """Move a swing so its first block lands on `cell`; the rest of the stack keeps its shape."""
    dx, dy = cell[0] - first["x"], cell[1] - first["y"]
    for n in stack:
        if not (0 <= n["x"] + dx <= 3 and 0 <= n["y"] + dy <= 2):
            raise OpError("part of the stack would leave the grid")
    for n in stack:
        n["x"], n["y"] = n["x"] + dx, n["y"] + dy


def _in_range(o: dict, b0: float, b1: float) -> bool:
    return b0 - 1e-4 <= o["b"] < b1 - 1e-4


def _shift(o: dict, db: float) -> dict:
    o = dict(o)
    o["b"] = round(o["b"] + db, 4)
    if "tb" in o:
        o["tb"] = round(o["tb"] + db, 4)
    return o


def _mirror(o: dict, kind: str) -> dict:
    o = dict(o)
    if "c" in o:
        o["c"] = 1 - o["c"]
    w = int(o.get("w", 1)) if kind == "obstacles" else 1
    o["x"] = 4 - w - int(o["x"])
    if "tx" in o:
        o["tx"] = 3 - int(o["tx"])
    if "d" in o and kind != "obstacles":
        o["d"] = ME.H_MIRROR[int(o["d"])]
    if kind == "sliders":
        o["tc"] = ME.H_MIRROR[int(o["tc"])]      # an arc's tc is its tail CUT, not a colour
    return o


def _follow_arcs(m: ME.Map, had: set) -> list[str]:
    """Arcs follow their notes: re-aim to the note at each end, drop an arc whose end note this step removed, keep one
    arc per hand and start. An end that never had a note (some imported maps) is left as it is."""
    at = {(round(n["b"], 3), n["c"]): n for n in m.notes}
    keep: dict = {}
    dropped = 0
    for a in m.dat["sliders"]:
        ends = [(round(a[k], 3), a["c"]) for k in ("b", "tb")]
        if any(e in had and e not in at for e in ends):
            dropped += 1
            continue
        h, tl = (at.get(e) for e in ends)
        if h:
            a.update(x=h["x"], y=h["y"], d=h["d"])
        if tl:
            a.update(tx=tl["x"], ty=tl["y"], tc=tl["d"])
        dropped += ends[0] in keep
        keep[ends[0]] = a
    m.dat["sliders"][:] = keep.values()
    return [f"{dropped} arc(s) dropped with their notes or replaced"] if dropped else []


def _step(addr: str, n: int) -> str:
    """A bar.beat.sub address moved by n sixteenths."""
    a = [int(x) for x in addr.split(".")] + [1, 0][len(addr.split(".")) - 1:]
    k = (a[0] - 1) * 16 + (a[1] - 1) * 4 + a[2] + n
    return f"{k // 16 + 1}.{k % 16 // 4 + 1}.{k % 4}"


def _expand_light(line: str) -> list[str]:
    """`@65.3.0 ring,center,left fL,fR cut` = one light op per event (see the ops list)."""
    q = line.split("#")[0].split()
    addrs = [q[0][1:]]
    if ":" in addrs[0]:                                   # @57,59-61:2.0 = the same cue in several bars
        bars, rest = addrs[0].split(":")
        addrs = [f"{b}.{rest}" for x in bars.split(",") for b in range(int(x.split("-")[0]), int(x.split("-")[-1]) + 1)]
    out = []
    for a in addrs:
        if len(q) == 2 and q[1] in ("spin", "zoom", "spin+zoom"):
            out += [f"light {a} {g} 1" for g in q[1].split("+")]
        elif len(q) == 3 and q[1] == "speed":
            out += [f"light {a} {g} {q[2]}" for g in ("lspeed", "rspeed")]
        elif len(q) >= 3:
            step = next((int(x[1:]) for x in q[3:] if x[0] == ">"), 1)
            cut = next((int(x[3:] or 1) for x in q[3:] if x.startswith("cut")), 0)
            seq, vals = q[1].split(","), q[2].split(",")
            for i in range(max(len(seq), len(vals))):
                g, v = seq[i % len(seq)], vals[i % len(vals)]
                at = _step(a, i * step)
                short = {"b": "back", "g": "ring", "l": "left", "r": "right", "c": "center"}
                for x in short.values() if g == "all" else [short.get(y, y) for y in g.split("+")]:
                    out.append(f"light {at} {x} {v}")
                    if cut:
                        out.append(f"light {_step(at, cut)} {x} off")
        else:
            raise OpError(f"light line needs `@bar.beat.sub GROUPS VALUES [>step] [cutN]`, got {line!r}")
    return out


def expand(line: str) -> list[str]:
    """`33.1.0 L10↓ R20↓ kick` = one note op per hand, `@33.1.0 back fL` = lights; anything else passes through unchanged."""
    q = line.split("#")[0].split()
    if q and q[0][0] == "@":
        return _expand_light(line)
    if len(q) < 2 or not q[0][0].isdigit():
        return [line]
    hands = [x for x in q[1:] if re.fullmatch(r"[LR]\d\d(\+\d\d)*\D\S*", x)]
    snd = [x for x in q[1:] if x not in hands]
    if not hands or len(snd) > 1:
        raise OpError(f"compact line needs `bar.beat.sub L10↓ R20↓ [sound]`, got {line!r}")
    out = []
    for x in hands:
        cells, cut = re.fullmatch(r"[LR]((?:\d\d)(?:\+\d\d)*)(.+)", x).groups()
        first, *more = cells.split("+")
        out.append(f"note {q[0]} {x[0]} {first[0]},{first[1]} {cut}" + (f" {snd[0]}" if snd else ""))
        out += [f"stack {q[0]} {x[0]} {e[0]},{e[1]}" for e in more]
    return out


def apply_op(s: Session, m: ME.Map, line: str) -> tuple[str, list[float]]:
    """Apply one op line to the loaded map. Returns (what happened, beats touched)."""
    a = shlex.split(line)
    if not a:
        return "", []
    op, args = a[0].lower(), a[1:]
    dat = m.dat
    try:
        if op in ("note", "place"):
            b, c, (x, y), d = s.beat(args[0]), ME.parse_hand(args[1]), ME.parse_cell(args[2]), ME.parse_cut(args[3])
            old = _blocks(m, b, c)
            for o in old:
                dat["colorNotes"].remove(o)
            new_n = {"b": b, "x": x, "y": y, "c": c, "d": d, "a": 0}
            if len(args) > 4:
                import intent as IN
                new_n["customData"] = {"snd": IN.parse(args[4])}
            dat["colorNotes"].append(new_n)
            return f"{'LR'[c]} {x},{y}{ME.ARROW[d]} at {args[0]}" + (f" = {args[4]}" if len(args) > 4 else "") + (" (replaced)" if old else ""), [b]
        if op == "stack":
            b, c, (x, y) = s.beat(args[0]), ME.parse_hand(args[1]), ME.parse_cell(args[2])
            h = _find(m, b, c)
            if any((n["x"], n["y"]) == (x, y) for n in m.at(b)):
                raise OpError(f"{x},{y} is taken at {args[0]}")
            new_n = {**{k: v for k, v in h.items() if k != "customData"}, "x": x, "y": y}
            if "customData" in h:
                new_n["customData"] = dict(h["customData"])
            dat["colorNotes"].append(new_n)
            dx, dy = x - h["x"], y - h["y"]
            way = WAY.get(int(h["d"]))
            off = max(abs(dx), abs(dy)) > 1 or (way and way[0] * dy != way[1] * dx)
            return f"{'LR'[c]} at {args[0]} also takes {x},{y}" + (" ← not in line with the cut: one swing will not take both" if off else ""), [b]
        if op == "name":                                        # one address at a time: naming a note means reading it
            import intent as IN
            b = s.beat(args[0])
            cs = [ME.parse_hand(args[1])] if len(args) > 2 else [0, 1]
            hit = [n for n in m.at(b) if n["c"] in cs]
            if not hit:
                raise OpError(f"no note at {args[0]}")
            snd = IN.parse(args[-1])
            for n in hit:
                n.setdefault("customData", {})["snd"] = snd
            return f"{args[0]} plays {snd}", [b]
        if op == "del":
            b = s.beat(args[0])
            cs = [ME.parse_hand(args[1])] if len(args) > 1 else [0, 1]
            gone = [n for n in m.at(b) if n["c"] in cs]
            if not gone:
                raise OpError("no note there")
            for n in gone:
                dat["colorNotes"].remove(n)
            return f"deleted {len(gone)} at {args[0]}", [b]
        if op == "cut":
            b, c = s.beat(args[0]), ME.parse_hand(args[1])
            n = _find(m, b, c)
            for x in _blocks(m, b, c):
                x["d"] = ME.parse_cut(args[2])
            return f"{'LR'[c]} at {args[0]} now {ME.ARROW[n['d']]}", [b]
        if op == "cell":
            b, c = s.beat(args[0]), ME.parse_hand(args[1])
            n = _find(m, b, c)
            _recell(_blocks(m, b, c), n, ME.parse_cell(args[2]))
            return f"{'LR'[c]} at {args[0]} now {n['x']},{n['y']}", [b]
        if op == "move":
            b, c, b2 = s.beat(args[0]), ME.parse_hand(args[1]), s.beat(args[2])
            n = _find(m, b, c)
            stack = _blocks(m, b, c)
            for x in stack:
                x["b"] = b2
            for arc in dat["sliders"]:               # an arc goes with its note
                if arc["c"] == c:
                    for k in ("b", "tb"):
                        if ME._near(arc[k], b):
                            arc[k] = b2
            for t in args[3:]:
                if "," in t:
                    _recell(stack, n, ME.parse_cell(t))
                else:
                    for x in stack:
                        x["d"] = ME.parse_cut(t)
            return f"moved {'LR'[c]} {args[0]} → {args[2]}", [b, b2]
        if op == "bomb":
            b, (x, y) = s.beat(args[0]), ME.parse_cell(args[1])
            dat["bombNotes"].append({"b": b, "x": x, "y": y})
            return f"bomb {x},{y} at {args[0]}", [b]
        if op == "unbomb":
            b = s.beat(args[0])
            cell = ME.parse_cell(args[1]) if len(args) > 1 else None
            gone = [o for o in dat["bombNotes"] if ME._near(o["b"], b) and (cell is None or (o["x"], o["y"]) == cell)]
            for o in gone:
                dat["bombNotes"].remove(o)
            return f"removed {len(gone)} bomb(s) at {args[0]}", [b]
        if op == "wall":
            b0, x = s.beat(args[0]), int(args[2])
            b1 = b0 + float(args[1][:-2]) / 1000 / s.spb if args[1].endswith("ms") else s.beat(args[1])
            w, y, h = 1, 0, 5
            for t in args[3:]:
                if t == "full":
                    y, h = 0, 5
                elif t == "crouch":
                    y, h = 2, 3
                elif "," in t:
                    y, h = (int(v) for v in t.split(","))
                else:
                    w = int(t)
            if b1 <= b0:
                raise OpError("wall end must be after its start")
            dat["obstacles"].append({"b": b0, "d": round(b1 - b0, 4), "x": x, "y": y, "w": w, "h": h})
            return f"wall x={x} w={w} {'crouch' if y == 2 else 'full' if (y, h) == (0, 5) else f'y={y} h={h}'} {args[0]}→{args[1]}", [b0, b1]
        if op == "walls":
            b0, b1, x = s.beat(args[0]), s.beat(args[1]), int(args[2])
            step = .25 / int(args[-1] if len(args) > 3 else 2)
            k = round((b1 - b0) / step)
            if not 0 < k <= 64:
                raise OpError("a roll runs from A0 up to a later A1, at most 64 walls")
            dat["obstacles"] += [{"b": b0 + i * step, "d": round(.016 / s.spb, 4), "x": x, "y": 2, "w": 1, "h": 3} for i in range(k)]
            return f"{k} thin walls in lane {x}, {args[0]} up to {args[1]}", [b0, b1]
        if op == "unwall":
            b = s.beat(args[0])
            end = s.beat(args[1]) if len(args) > 1 else None
            gone = [o for o in dat["obstacles"] if ME._near(o["b"], b) or (end is not None and b < o["b"] < end - 1e-3)]
            for o in gone:
                dat["obstacles"].remove(o)
            return f"removed {len(gone)} wall(s) at {args[0]}", [b]
        if op == "arc":
            b, c, b2 = s.beat(args[0]), ME.parse_hand(args[1]), s.beat(args[2])
            h, t = _find(m, b, c), _find(m, b2, c)
            mu = float(args[3]) if len(args) > 3 else 1.0
            dat["sliders"].append({"c": c, "b": b, "x": h["x"], "y": h["y"], "d": h["d"], "mu": mu,
                                   "tb": b2, "tx": t["x"], "ty": t["y"], "tc": t["d"], "tmu": mu, "m": 0})
            return f"arc {'LR'[c]} {args[0]} → {args[2]}", [b, b2]
        if op == "unarc":
            b, c = s.beat(args[0]), ME.parse_hand(args[1])
            gone = [a for a in dat["sliders"] if a["c"] == c and ME._near(a["b"], b)]
            for a in gone:
                dat["sliders"].remove(a)
            return f"removed {len(gone)} arc(s) {'LR'[c]} at {args[0]}", [b]
        if op == "chain":
            b, c, (tx, ty) = s.beat(args[0]), ME.parse_hand(args[1]), ME.parse_cell(args[2])
            rest = args[3:]
            b2 = s.beat(rest.pop(0)) if rest and "." in rest[0] else b + .018 / s.spb       # top mappers: 0.016-0.054 s, 5 links
            h = _find(m, b, c)
            sc = int(rest[0]) if rest else 5
            dat["burstSliders"].append({"c": c, "b": b, "x": h["x"], "y": h["y"], "d": h["d"], "tb": b2,
                                        "tx": tx, "ty": ty, "sc": sc, "s": 1.0})
            way = WAY.get(int(h["d"]))
            off = way and way[0] * (tx - h["x"]) + way[1] * (ty - h["y"]) <= 0
            return (f"chain {'LR'[c]} {args[0]} → {tx},{ty} ({sc} links, {(b2 - b) * s.spb * 1000:.0f} ms)"
                    + (" ← the tail does not lie along the cut" if off else "")), [b, b2]
        if op == "light":
            import stage as ST
            b, grp = s.beat(args[0]), args[1].lower()
            if grp not in ST.GROUP_NAMES:
                raise OpError(f"light group must be one of {' '.join(ST.GROUP_NAMES)}")
            v = args[2]
            if v.lower() == "off":
                i = 0
            elif v.lstrip("-").isdigit():
                i = int(v)
            else:
                v, _, br = v.partition(".")               # fL.6 = brightness 0.6
                kind, side = v[:-1], v[-1:].upper()
                kind = {"o": "on", "F": "flash", "f": "fade", "t": "glide"}.get(kind, kind.lower())
                table = {"on": 1, "flash": 2, "fade": 3, "glide": 4}
                if v.lower() == "x":
                    i = 0
                elif kind not in table or side not in ("L", "R", "W"):
                    raise OpError("light value: off (x), on/flash/fade/glide (o F f t) + L|R|W, e.g. flashL or fW.6, or a number")
                else:
                    i = table[kind] + {"R": 0, "L": 4, "W": 8}[side]
                if br:
                    args = [*args[:3], "." + br]
            f = float(args[3]) if len(args) > 3 else 1.0
            et, ev = ST.GROUP_NAMES[grp], dat.setdefault("basicBeatmapEvents", [])
            here = [e for e in ev if abs(e["b"] - b) < 1e-3 and e["et"] == et]
            if et in (0, 1, 2, 3, 4) and i == 0 and any(e["i"] for e in here):
                return f"light {grp} already starts again at {args[0]}: no off needed", [b]
            dat["basicBeatmapEvents"] = [e for e in ev if not any(e is h for h in here)] + [{"b": b, "et": et, "i": i, "f": f}]
            dat["basicBeatmapEvents"].sort(key=lambda e: e["b"])
            return f"light {grp} {v} at {args[0]}", [b]
        if op == "boost":
            b = s.beat(args[0])
            dat.setdefault("colorBoostBeatmapEvents", []).append({"b": b, "o": args[1].lower() == "on"})
            dat["colorBoostBeatmapEvents"].sort(key=lambda e: e["b"])
            return f"boost {args[1]} at {args[0]}", [b]
        if op == "lights" and args and args[0] == "clear":
            a0, a1 = s.bar_range(args[1])
            lo, hi = s.bar_beats(a0, a1)
            n = 0
            for k in ("basicBeatmapEvents", "colorBoostBeatmapEvents"):
                keep = [o for o in dat.get(k, []) if not _in_range(o, lo, hi)]
                n += len(dat.get(k, [])) - len(keep)
                dat[k] = keep
            return f"cleared {n} light events in bars {a0}-{a1}", [lo, hi - 1e-3]
        if op == "unlight":                                     # remove the light events at one time
            import stage as ST
            b = s.beat(args[0])
            grp = ST.GROUP_NAMES[args[1].lower()] if len(args) > 1 else None
            ev = dat.get("basicBeatmapEvents", [])
            keep = [e for e in ev if not (abs(e["b"] - b) < 1e-3 and (grp is None or e["et"] == grp))]
            dat["basicBeatmapEvents"] = keep
            return f"removed {len(ev) - len(keep)} light event(s) at {args[0]}", [b]
        if op == "lights" and args and args[0] == "copy":      # a lit phrase onto its musical repeat
            a0, a1 = s.bar_range(args[1])
            lo, hi = s.bar_beats(a0, a1)
            db = (int(args[2]) - a0) * 4
            n = 0
            for k in ("basicBeatmapEvents", "colorBoostBeatmapEvents"):
                src = [o for o in dat.get(k, []) if _in_range(o, lo, hi)]
                dat[k] = [o for o in dat.get(k, []) if not _in_range(o, lo + db, hi + db)]
                dat[k] += [_shift(o, db) for o in src]
                dat[k].sort(key=lambda e: e["b"])
                n += len(src)
            return f"copied {n} light events from bars {a0}-{a1} to {int(args[2])}-", [lo + db, hi + db - 1e-3]
        if op == "blank":                                       # notes only: the lights, walls and bombs stay
            a0, a1 = s.bar_range(args[0])
            lo, hi = s.bar_beats(a0, a1)
            cs = [ME.parse_hand(args[1])] if len(args) > 1 else [0, 1]
            n = 0
            for k in ("colorNotes", "sliders", "burstSliders"):
                keep = [o for o in dat[k] if o["c"] not in cs or not (_in_range(o, lo, hi) or lo - 1e-3 <= o.get("tb", -9) < hi - 1e-3)]
                n += len(dat[k]) - len(keep)
                dat[k] = keep
            return f"blanked bars {a0}-{a1} ({n} notes and arcs)", [lo, hi - 1e-3]
        if op == "restore":                                    # bars a..b as they stood after an earlier step: notes, arcs, walls
            a0, a1 = s.bar_range(args[0])
            lo, hi = s.bar_beats(a0, a1)
            old = Session(f"{s.id}@{int(args[1].lstrip('@'))}").map().dat
            n = 0
            for k in KINDS:
                back = [json.loads(json.dumps(o)) for o in old[k] if _in_range(o, lo, hi)]
                dat[k] = [o for o in dat[k] if not _in_range(o, lo, hi)] + back
                n += len(back)
            return f"restored bars {a0}-{a1} from step {args[1].lstrip('@')} ({n} objects; lights untouched)", [lo, hi - 1e-3]
        if op in ("clear", "copy", "mirror"):
            a0, a1 = s.bar_range(args[0])
            lo, hi = s.bar_beats(a0, a1)
            if op == "clear":
                n = 0
                for k in KINDS:
                    keep = [o for o in dat[k] if not _in_range(o, lo, hi)]
                    n += len(dat[k]) - len(keep)
                    dat[k] = keep
                return f"cleared bars {a0}-{a1} ({n} objects)", [lo, hi - 1e-3]
            if op == "mirror":
                for k in KINDS:
                    dat[k] = [(_mirror(o, k) if _in_range(o, lo, hi) else o) for o in dat[k]]
                return f"mirrored bars {a0}-{a1}", [lo, hi - 1e-3]
            c0 = int(args[1])
            db = (c0 - a0) * 4
            mir = len(args) > 2 and args[2] == "mirror"
            tlo, thi = lo + db, hi + db
            n = 0
            for k in KINDS:
                src = [o for o in dat[k] if _in_range(o, lo, hi)]
                dat[k] = [o for o in dat[k] if not _in_range(o, tlo, thi)]
                for o in src:
                    o2 = _shift(o, db)
                    dat[k].append(_mirror(o2, k) if mir else o2)
                    n += 1
            return f"copied bars {a0}-{a1} → {c0}-{c0 + a1 - a0}{' mirrored' if mir else ''} ({n} objects)", [tlo, thi - 1e-3]
    except (IndexError, ValueError) as e:
        raise OpError(f"{line!r}: wrong arguments ({e}); see `session.py --help`")
    except ME.EditError as e:
        raise OpError(f"{line!r}: {e}")
    raise OpError(f"unknown op {op!r}")


def _facts(m: ME.Map) -> dict[str, set]:
    try:
        return ME._problems(m)
    except Exception:  # noqa: BLE001
        return {k: set() for k in FACT_LABEL}


def do(s: Session, lines: list[str], why: str) -> str:
    """Apply op lines as ONE step (one undo). Every line is applied; facts are reported, never refused."""
    lines = [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        return "nothing to do"
    if s.step is not None:
        raise OpError(f"{s.id}@{s.step} is a past step, read only")
    m = s.map()
    before = _facts(m)
    had = {(round(n["b"], 3), n["c"]) for n in m.notes}
    snap_n = len(list((s.dir / "snap").glob("*.json"))) + 1
    (s.dir / "snap" / f"{snap_n:05d}.json").write_text(json.dumps(m.dat))
    done, touched, errors = [], [], []
    for ln in lines:
        try:
            msg, bs = apply_op(s, m, ln)
            done.append(msg)
            touched += bs
        except OpError as e:
            errors.append(f"{ln.strip()}: {e}")
    done += _follow_arcs(m, had)
    m.write()
    after = _facts(m)
    new_f = {k: sorted(after[k] - before[k]) for k in after}
    gone_f = {k: sorted(before[k] - after[k]) for k in after}
    n = len(s._hist())
    s._append({"n": n, "t": now_est(), "ops": lines, "why": why, "snap": snap_n,
               "errors": errors,
               "facts_new": {k: [[s.addr(b), "LR"[c]] for b, c in v] for k, v in new_f.items() if v},
               "facts_cleared": {k: len(v) for k, v in gone_f.items() if v}})
    out = [f"step {n}: {len(done)} op(s) applied" + (f", {len(errors)} not understood" if errors else "")]
    if len(done) <= 12:
        out += [f"  {d}" for d in done]
    out += [f"  ✗ {e}" for e in errors]
    for k, v in new_f.items():
        if v:
            out.append(f"  fact: {FACT_LABEL[k]} at " + ", ".join(f"{s.addr(b)} {'LR'[c]}" for b, c in v[:8])
                       + (" …" if len(v) > 8 else ""))
    for k, v in gone_f.items():
        if v:
            out.append(f"  cleared: {len(v)} × {FACT_LABEL[k]}")
    if touched:
        bars = sorted({int(math.floor((b - s.off) / 4)) + 1 for b in touched})
        out.append(f"  bars touched: {bars[0]}-{bars[-1]}" if len(bars) > 1 else f"  bar touched: {bars[0]}")
    return "\n".join(out)


def undo(s: Session) -> str:
    h = s._hist()
    live = [r for r in h if r.get("snap") and not r.get("undone")]
    undone_ids = {r["undoes"] for r in h if "undoes" in r}
    live = [r for r in live if r["n"] not in undone_ids]
    if not live:
        return "nothing to undo"
    r = live[-1]
    m = s.map()
    m.dat = json.loads((s.dir / "snap" / f"{r['snap']:05d}.json").read_text())
    m.write()
    s._append({"n": len(h), "t": now_est(), "ops": ["undo"], "why": f"undo step {r['n']}", "undoes": r["n"]})
    return f"undid step {r['n']}: {r['why']}"


def history(s: Session, last: int = 20) -> str:
    out = []
    for r in s._hist()[-last:]:
        ops = r["ops"]
        o = ops[0] if len(ops) == 1 else f"{len(ops)} ops ({ops[0]} …)"
        f = r.get("facts_new") or {}
        fs = "; ".join(f"{len(v)} {FACT_LABEL[k]}" for k, v in f.items())
        out.append(f"{r['n']:4d} {r['t'][11:16]}  {o:42.42s}  why: {r['why']}" + (f"  [new: {fs}]" if fs else ""))
    return "\n".join(out)


# ───────────────────────────────────────────────────────────── views
def _map_rows(s: Session, m: ME.Map, parity: dict):
    """Rows for songscore.bars_text: L and R hands (cell + cut + parity), bombs, walls, arcs/chains."""
    spb = s.spb
    notes = m.notes
    viol = parity

    def rows(bar, t0, cell, n, w):
        b0 = s.off + (bar - 1) * 4        # the session's own grid: sessions made before 2026-12-22 sit ~20 ms early
        cb = cell / spb
        def idx(b):
            return int(math.floor((b - b0) / cb + 0.5))
        out = []
        for c, nm in ((0, "L map"), (1, "R map")):
            cells = ["·"] * n
            stack = collections.Counter(round(nt["b"], 3) for nt in notes if nt["c"] == c)
            for nt in notes:
                if nt["c"] != c:
                    continue
                i = idx(nt["b"])
                if 0 <= i < n:
                    off = abs((nt["b"] - b0) / cb - i) > 0.05
                    p = viol.get((round(nt["b"], 3), c), "")
                    cells[i] = f"{nt['x']}{nt['y']}{ME.ARROW[nt['d']]}{'²' if stack[round(nt['b'], 3)] > 1 else ''}{p}{'~' if off else ''}"
            for a in m.dat["sliders"]:
                if a["c"] == c:
                    for bb, mark in ((a["b"], "("), (a["tb"], ")")):
                        i = idx(bb)
                        if 0 <= i < n and cells[i] != "·":
                            cells[i] += mark
            for ch in m.dat["burstSliders"]:
                if ch["c"] == c:
                    i = idx(ch["b"])
                    if 0 <= i < n:
                        cells[i] += "⛓"
            out.append(f"{nm:11s}" + "".join(x[:w].ljust(w) for x in cells).rstrip())
        bombs = ["·"] * n
        anyb = False
        for o in m.dat["bombNotes"]:
            i = idx(o["b"])
            if 0 <= i < n:
                bombs[i] = f"b{o['x']}{o['y']}"
                anyb = True
        if anyb:
            out.append(f"{'bombs':11s}" + "".join(x[:w - 1].ljust(w) for x in bombs).rstrip())
        walls = [""] * n
        for o in m.dat["obstacles"]:
            for i in range(n):
                bb = b0 + i * cb
                if o["b"] - 1e-3 <= bb < o["b"] + o["d"]:
                    lanes = "".join(str(x) for x in range(int(o["x"]), int(o["x"]) + int(o["w"])))
                    walls[i] = (walls[i] + ("c" if o.get("y", 0) >= 2 else "") + lanes)[:w - 1]
        if any(walls):
            out.append(f"{'walls':11s}" + "".join((x or "·").ljust(w) for x in walls).rstrip())
        return out
    return rows


def swing_tags(s: Session, m: ME.Map) -> dict:
    """(beat, color) -> 'F'/'B' per swing: 'r' added when the hand cuts the same way as before, '!' when it had under 0.2 s to go back.

    From BeatLeader's analyzer. Our own simulator guesses sideways cuts wrong about half the time (175 of 387 in seven human
    maps, 2026-12-23; under 1 % on every other cut), so it is only the stand-in when the analyzer is not built."""
    if not m.notes:
        return {}
    try:
        sw = s.swings()
    except (OSError, RuntimeError):
        return _parity_tags(m)
    out: dict = {}
    for c in (0, 1):
        beats = np.array(sorted({float(n["b"]) for n in m.notes if int(n["c"]) == c}))
        last = None
        for x in sorted((x for x in sw if x["c"] == c), key=lambda x: x["b"]):
            b = float(beats[np.abs(beats - x["b"]).argmin()])
            same = last is not None and last["fore"] == x["fore"]
            out[(round(b, 3), c)] = ("F" if x["fore"] else "B") + (("!" if (x["b"] - last["b"]) * s.spb < .2 else "r") if same else "")
            last = x
    return out


def _parity_tags(m: ME.Map) -> dict:
    """(beat, color) -> 'F'/'B' per swing start, '!' added on a parity break (swing_sim)."""
    from beatsaber_automapper.evaluation import swing_sim as ss

    class _N:
        __slots__ = ("beat", "x", "y", "color", "direction")

        def __init__(self, n):
            self.beat, self.x, self.y, self.color, self.direction = (
                float(n["b"]), int(n["x"]), int(n["y"]), int(n["c"]), int(n["d"]))

    class _BM:
        def __init__(self, notes):
            self.color_notes = sorted((_N(n) for n in notes), key=lambda n: (n.beat, n.color))
            self.bomb_notes = []
    tags = {}
    if not m.notes:
        return tags
    card = ss.simulate(_BM(m.notes), bpm=m.bpm)
    for color, hand in card.per_hand.items():
        for sw in hand.swings:
            t = "F" if int(sw.parity) == 0 else "B"
            if sw.reset_kind == "violation":
                t += "!"
            elif sw.is_reset:
                t += "r"             # same direction again, but with time to re-swing (not a break)
            tags[(round(sw.beat, 3), color)] = t
    return tags


def quick_resets(tags: dict, spb: float, under: float = .3) -> list[tuple[float, int, float]]:
    """(beat, hand, seconds since that hand's last cut) where a hand repeats its direction with too little time to re-swing."""
    last: dict = {}
    out = []
    for (b, c), v in sorted(tags.items()):
        if v.endswith("r") and c in last and (b - last[c]) * spb < under:
            out.append((b, c, (b - last[c]) * spb))
        last[c] = b
    return out


def same_bars(s: Session, m: ME.Map) -> list[list[int]]:
    """Groups of bars with exactly the same cuts. A planned return makes a section recognisable (see `returns`); one you did not know about is filler."""
    bars: dict[int, list] = {}
    for n in m.notes:
        bar, rest = s.addr(n["b"]).split(".", 1)
        bars.setdefault(int(bar), []).append((rest, n["c"], n["x"], n["y"], n["d"]))
    groups: dict[tuple, list[int]] = {}
    for bar in sorted(bars):
        groups.setdefault(tuple(sorted(bars[bar])), []).append(bar)
    return [g for g in groups.values() if len(g) > 1]


def view(s: Session, bars: str, sub: int = 4, song_rows: bool = True) -> str:
    b0, b1 = s.bar_range(bars)
    m = s.map()
    rows = _map_rows(s, m, swing_tags(s, m))
    txt = SS.bars_text(s.score, b0, b1, sub=sub, extra_rows=rows, legend=False)
    if not song_rows:
        keep = [ln for ln in txt.splitlines() if ln.startswith(("──", "L map", "R map", "bombs", "walls"))
                or ln.strip().startswith("1 ")]
        txt = "\n".join(keep)
    return txt + ("\n\n# map cells: xy + cut, then F/B = forehand/backhand swing (! = parity break, r = a timed reset), "
                  "² = one swing through a stack of blocks, • = a dot (any direction), ( ) arc head/tail, ⛓ chain head, ~ off these cells (try --sub 3/8); walls = lanes covered "
                  "(c = crouch)")


def stats(s: Session) -> str:
    m = s.map()
    sc = s.score
    g = sc["grid"]
    notes = m.notes
    tags = swing_tags(s, m)
    breaks = sum(1 for v in tags.values() if v.endswith("!"))
    facts = _facts(m)
    out = [f"# {s.id}: {len(notes)} notes (L {sum(n['c'] == 0 for n in notes)} / R {sum(n['c'] == 1 for n in notes)}), "
           f"{len(m.dat['bombNotes'])} bombs, {len(m.dat['obstacles'])} walls, {len(m.dat['sliders'])} arcs, "
           f"{len(m.dat['burstSliders'])} chains · {g['bpm']:.2f} BPM · NJS {s.meta['njs']}",
           "# stage: " + _stage_line(s, m),
           "# facts: " + ", ".join(f"{len(v)} {FACT_LABEL[k]}" for k, v in facts.items()) + f" ({breaks} swings tagged !)"]
    quick = quick_resets(tags, s.spb)
    out.append("# same way twice within 0.3 s (a hitch; in 9 of 10 top maps it never happens): "
               + (", ".join(f"{s.addr(b)} {'LR'[c]} {g:.2f} s" for b, c, g in quick) or "none"))
    out.append("# bars with exactly the same cuts (did you mean each return?): "
               + (", ".join("=".join(map(str, g)) for g in same_bars(s, m)) or "none"))
    if notes:
        t = sorted(n["b"] * s.spb for n in notes)
        out.append(f"# whole song: {len(notes) / max(t[-1] - t[0], 1e-6):.2f} NPS between first and last note "
                   f"({_mm(t[0])}–{_mm(t[-1])})")
        # the shape of the swings, to hold against human maps (Expert/Expert+ in data/topmaps at 105-145 BPM:
        # diagonals 0.20-0.53, doubles 0.05-0.51 of note times)
        diag = sum(1 for n in notes if n["d"] in (4, 5, 6, 7)) / len(notes)
        dot = sum(1 for n in notes if n["d"] == 8) / len(notes)
        times: dict = {}
        for n in notes:
            times.setdefault(round(n["b"], 3), set()).add(n["c"])
        dbl = sum(1 for v in times.values() if len(v) == 2) / len(times)
        rows = [sum(1 for n in notes if n["y"] == y) / len(notes) for y in (0, 1, 2)]
        out.append(f"# swings: diagonals {diag:.2f} · dots {dot:.2f} · doubles {dbl:.2f} of note times · "
                   f"rows bottom/mid/top {rows[0]:.2f}/{rows[1]:.2f}/{rows[2]:.2f}")
    out.append(f"{'section':10s} {'bars':>9s} {'notes':>6s} {'NPS':>5s}  energy  empty bars")
    for sec in sc["sections"]:
        lo, hi = s.bar_beats(sec["bar0"], sec["bar0"] + sec["bars"] - 1)
        ns = [n for n in notes if lo <= n["b"] < hi]
        dur = sec["bars"] * g["bar_s"]
        empty = [sec["bar0"] + i for i in range(sec["bars"])
                 if not any(s.bar_beats(sec["bar0"] + i, sec["bar0"] + i)[0] <= n["b"] < s.bar_beats(sec["bar0"] + i, sec["bar0"] + i)[1] for n in ns)]
        e = sc["energy"][sec["bar0"] - 1: sec["bar0"] - 1 + sec["bars"]]
        out.append(f"{sec['label'] + ('*' if sec['repeat_of_bar'] else ''):10s} {sec['bar0']:>4d}-{sec['bar0'] + sec['bars'] - 1:<4d} "
                   f"{len(ns):6d} {len(ns) / dur:5.2f}  {sum(e) / len(e):4.1f}    {_ranges(empty)}")
    return "\n".join(out)


def _stage_line(s: Session, m: ME.Map) -> str:
    import stage as ST
    pal = s.meta.get("palette", {}).get("name", "default")
    return f"palette {pal} · env {s.meta.get('env', 'default')} · lights {s.meta.get('lights', 'none')}: " + ST.stats(m.dat)


def _mm(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def _ranges(xs: list[int]) -> str:
    if not xs:
        return "-"
    out, a, p = [], xs[0], xs[0]
    for x in xs[1:] + [None]:
        if x is not None and x == p + 1:
            p = x
            continue
        out.append(f"{a}" if a == p else f"{a}-{p}")
        if x is not None:
            a = p = x
    return ",".join(out)


def stage(s: Session, palette: str | None = None, colors: dict | None = None, lights: str | None = None,
          env: str | None = None, why: str = "") -> str:
    """Set colours / environment and (re)write the light show from the song score, as one undoable step."""
    import stage as ST
    m = s.map()
    snap_n = len(list((s.dir / "snap").glob("*.json"))) + 1
    (s.dir / "snap" / f"{snap_n:05d}.json").write_text(json.dumps(m.dat))
    out = []
    pal = None
    if palette or colors:
        pal = ST.palette(palette or s.meta.get("palette", {}).get("name", "classic").split("+")[0], colors)
        s.meta["palette"] = pal
        out.append(f"palette {pal['name']}: left {pal['left']} right {pal['right']} walls {pal['walls']}")
    if env:
        s.meta["env"] = env
        out.append(f"environment {env}")
    if pal or env:
        info = json.loads(m.blobs[m.info_name].decode("utf-8-sig"))
        ST.apply_info(info, s.meta["difficulty"], pal, env)
        m.blobs[m.info_name] = json.dumps(info, indent=2).encode()
    if lights:
        ev, boost = ST.show(s.score, lights, s.spb)
        m.dat["basicBeatmapEvents"], m.dat["colorBoostBeatmapEvents"] = ev, boost
        s.meta["lights"] = lights
        out.append(f"light show '{lights}': " + ST.stats(m.dat))
    m.write()
    (s.dir / "meta.json").write_text(json.dumps(s.meta, indent=1))
    n = len(s._hist())
    s._append({"n": n, "t": now_est(), "ops": [f"stage palette={palette} colors={colors} lights={lights} env={env}"],
               "why": why or "stage", "snap": snap_n})
    return f"step {n}: " + "; ".join(out) if out else "nothing set (see stage --list)"


def plan(s: Session, set_text: str | None = None, add: str | None = None) -> str:
    f = s.dir / "plan.md"
    if set_text is not None:
        f.write_text(set_text.rstrip() + "\n")
    if add is not None:
        with f.open("a") as fh:
            fh.write(f"\n- {now_est()}: {add}\n")
    return f.read_text()


def export(s: Session, install: bool = False) -> str:
    m = s.map()
    info = json.loads(m.blobs[m.info_name].decode("utf-8-sig"))
    stem = pathlib.Path(s.meta["audio"]).stem
    if info.get("_songName") == stem or info.get("_songName") == song_names(stem)[0] and not info.get("_songAuthorName"):
        info["_songName"], info["_songAuthorName"] = song_names(stem)
        m.blobs[m.info_name] = json.dumps(info, indent=2).encode()
        m.write()
    out = s.dir / f"{s.id}.zip"
    shutil.copy(s.zip, out)
    msg = [f"exported {out.relative_to(REPO)}"]
    if install:
        import subprocess
        r = subprocess.run([sys.executable, str(REPO / "scripts" / "deploy_maps.py"), "--keep-info", "--replace", str(out)],
                           capture_output=True, text=True)
        msg.append((r.stdout + r.stderr).strip()[-600:])
    return "\n".join(msg)


DIFF_ORDER = ["Easy", "Normal", "Hard", "Expert", "ExpertPlus"]


def mapset(ids: list[str], install: bool = False) -> str:
    """Put several sessions of one song (one difficulty each) into one map: one Info.dat listing every
    difficulty, each with its own NJS, colours and lights, plus the song. Sessions are not changed."""
    sess = [Session(i) for i in ids]
    keys = {(s.meta["audio"], s.meta["bpm"]) for s in sess}
    if len(keys) != 1:
        raise SystemExit(f"mapset: sessions are not one song: {sorted(keys)}")
    diffs = [s.meta["difficulty"] for s in sess]
    if len(set(diffs)) != len(diffs):
        raise SystemExit(f"mapset: a difficulty appears twice: {diffs}")
    sess.sort(key=lambda s: DIFF_ORDER.index(s.meta["difficulty"]))
    blobs: dict[str, bytes] = {}
    info = None
    entries = []
    for s in sess:
        m = s.map()
        i = json.loads(m.blobs[m.info_name].decode("utf-8-sig"))
        if info is None:
            info = i
            for name, b in m.blobs.items():
                if name != m.info_name and not name.endswith(".dat"):
                    blobs[name] = b            # the song (and cover, if any) once
        for st in i.get("_difficultyBeatmapSets", []):
            for d in st["_difficultyBeatmaps"]:
                blobs[d["_beatmapFilename"]] = m.blobs[d["_beatmapFilename"]]
                entries.append(d)
    stem = pathlib.Path(sess[0].meta["audio"]).stem
    if info.get("_songName") == stem and not info.get("_songAuthorName"):
        info["_songName"], info["_songAuthorName"] = song_names(stem)
    info["_difficultyBeatmapSets"] = [{"_beatmapCharacteristicName": "Standard", "_difficultyBeatmaps": entries}]
    out = SESSIONS / f"{sess[0].id.rsplit('-', 1)[0]}-Mapset.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("Info.dat", json.dumps(info, indent=2))
        for name, b in blobs.items():
            z.writestr(name, b)
    msg = [f"mapset {out.relative_to(REPO)}: " + ", ".join(f"{d['_difficulty']} (NJS {d['_noteJumpMovementSpeed']:g})" for d in entries)]
    if install:
        import subprocess
        r = subprocess.run([sys.executable, str(REPO / "scripts" / "deploy_maps.py"), "--keep-info", "--replace", str(out)],
                           capture_output=True, text=True)
        msg.append((r.stdout + r.stderr).strip()[-600:])
    return "\n".join(msg)


def preview(s: Session, bar: int = 1) -> str:
    import preview as PV
    return PV.write(s, bar)


def sheet(s: Session, bars: str, tw: int = 400) -> str:
    import preview as PV
    a, b = s.bar_range(bars)
    return PV.sheet(s, a, b, tw)


# ───────────────────────────────────────────────────────────── CLI
def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "new":
        ap = argparse.ArgumentParser(prog="session.py new")
        ap.add_argument("song")
        ap.add_argument("--diff", default="Expert", choices=["Easy", "Normal", "Hard", "Expert", "ExpertPlus"])
        ap.add_argument("--name")
        ap.add_argument("--force", action="store_true")
        a = ap.parse_args(argv[1:])
        s = new(a.song, a.diff, a.name, a.force)
        print(f"session {s.id} at {s.dir.relative_to(REPO)} · {s.meta['bpm']:.2f} BPM · "
              f"{s.score['grid']['n_bars']} bars · write your plan: session.py {s.id} plan --set '...'")
        return 0
    if argv[0] == "mapset":
        ap = argparse.ArgumentParser(prog="session.py mapset")
        ap.add_argument("sessions", nargs="+")
        ap.add_argument("--install", action="store_true")
        a = ap.parse_args(argv[1:])
        print(mapset(a.sessions, a.install))
        return 0
    if argv[0] == "list":
        for d in sorted(SESSIONS.glob("*/meta.json")):
            print(d.parent.name)
        return 0
    path = pathlib.Path(argv[0])
    if path.suffix.lower() == ".zip" or path.is_dir() and any(path.glob("*.dat")):     # anybody's map: read it with every view
        import study
        d = argv.index("--diff") if "--diff" in argv else 0
        s = study.Study(argv[0], argv[d + 1] if d else "")
        argv = argv[:d] + argv[d + 2:] if d else argv
        if (argv[1:2] or ["stats"])[0] not in READS:
            raise OpError(f"{path.name} is not a session: it can only be read ({' '.join(READS)})")
    else:
        s = Session(argv[0])
    cmd, rest = (argv[1] if len(argv) > 1 else "stats"), argv[2:]
    ap = argparse.ArgumentParser(prog=f"session.py {s.id} {cmd}")
    if cmd == "do":
        ap.add_argument("ops", nargs="*")
        ap.add_argument("--file", type=pathlib.Path)
        ap.add_argument("--why", default="")
        a = ap.parse_args(rest)
        lines = list(a.ops) + (a.file.read_text().splitlines() if a.file else [])
        lines = [q for ln in lines for q in expand(ln)]
        print(do(s, lines, a.why))
    elif cmd == "view":
        ap.add_argument("bars")
        ap.add_argument("--sub", type=int, default=4)
        ap.add_argument("--map-only", action="store_true")
        a = ap.parse_args(rest)
        print(view(s, a.bars, a.sub, not a.map_only))
    elif cmd == "stats":
        print(stats(s))
    elif cmd == "check":
        import check as CK
        ap.add_argument("bars", nargs="?")
        print(CK.report(s, ap.parse_args(rest).bars))
    elif cmd == "hear":
        import hear as HE
        print(HE.report(s, rest[0] if rest else None))
    elif cmd == "focus":
        raise SystemExit("focus is retired: its marks were wrong too often. Use: session.py ID hear [bars]")
    elif cmd == "missing":
        import missing as MI
        print(MI.report(s))
    elif cmd == "returns":
        import returns as RT
        ap.add_argument("bars", nargs="?")
        print(RT.report(s, ap.parse_args(rest).bars))
    elif cmd == "undo":
        print(undo(s))
    elif cmd == "history":
        ap.add_argument("--last", type=int, default=20)
        print(history(s, ap.parse_args(rest).last))
    elif cmd == "stage":
        import stage as ST
        ap.add_argument("--palette")
        ap.add_argument("--colors", nargs="*", default=[], help="key=#hex: left right env_left env_right walls boost_left boost_right")
        ap.add_argument("--lights", choices=ST.PRESETS)
        ap.add_argument("--env")
        ap.add_argument("--why", default="")
        ap.add_argument("--list", action="store_true")
        a = ap.parse_args(rest)
        if a.list:
            print(ST.listing())
        else:
            cols = dict(c.split("=", 1) for c in a.colors) if a.colors else None
            print(stage(s, a.palette, cols, a.lights, a.env, a.why))
    elif cmd == "plan":
        ap.add_argument("--set")
        ap.add_argument("--add")
        a = ap.parse_args(rest)
        print(plan(s, a.set, a.add))
    elif cmd == "preview":
        ap.add_argument("bar", type=int, nargs="?", default=1)
        print(preview(s, ap.parse_args(rest).bar))
    elif cmd == "motion":
        import preview
        ap.add_argument("bars")
        ap.add_argument("--width", type=int, default=230, help="pixels per still")
        a = ap.parse_args(rest)
        print(preview.sheet(s, *s.bar_range(a.bars), a.width, motion=True))
    elif cmd == "sheet":
        ap.add_argument("bars")
        ap.add_argument("--width", type=int, default=400, help="pixels per still")
        a = ap.parse_args(rest)
        print(sheet(s, a.bars, a.width))
    elif cmd == "lights":
        import lightview as LV
        ap.add_argument("bars")
        print(LV.of_session(s, ap.parse_args(rest).bars))
    elif cmd == "intent":
        import intent as IN
        ap.add_argument("bars")
        print(IN.text(s, ap.parse_args(rest).bars))
    elif cmd == "next":
        import strokes as SK
        ap.add_argument("addr")
        ap.add_argument("hand", choices=["L", "R", "l", "r"])
        a = ap.parse_args(rest)
        print(SK.nxt(s, a.addr, a.hand))
    elif cmd == "texture":
        import armpath as AP
        import strokes as SK
        print(SK.texture(s.swings()))
    elif cmd == "pace":
        import pace as PC
        ap.add_argument("bars", nargs="?")
        print(PC.report(s, ap.parse_args(rest).bars))
    elif cmd == "rhythm":
        import armpath as AP
        import strokes as SK
        print(SK.rhythm([{**x, "b": x["b"] - s.off} for x in s.swings()]))
    elif cmd == "shape":
        import strokes as SK
        ap.add_argument("bars")
        print(SK.shape(s, ap.parse_args(rest).bars))
    elif cmd == "travel":
        import travel as TR
        ap.add_argument("bars", nargs="?")
        print(TR.report(s, ap.parse_args(rest).bars))
    elif cmd == "figures":
        import figures as FG
        ap.add_argument("bars", nargs="?")
        print(FG.report(s, ap.parse_args(rest).bars))
    elif cmd == "hands":
        import hands as HD
        ap.add_argument("bars", nargs="?")
        print(HD.report(s, ap.parse_args(rest).bars))
    elif cmd == "pushes":
        import pushes as PU
        ap.add_argument("bars", nargs="?")
        print(PU.text(s, ap.parse_args(rest).bars))
    elif cmd == "arms":
        import armpath as AP
        ap.add_argument("bars")
        print(AP.of_session(s, ap.parse_args(rest).bars))
    elif cmd == "export":
        ap.add_argument("--install", action="store_true")
        print(export(s, ap.parse_args(rest).install))
    else:
        print(f"unknown command {cmd!r}\n{__doc__}")
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except OpError as e:
        print(f"error: {e}")
        sys.exit(2)
