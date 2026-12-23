#!/usr/bin/env python
"""STUDY — read a published map with the same views as your own session (score rows, arm path, unanswered sounds).

    python agent_mapper/study.py 32693 35-42 --diff ExpertPlus              # the song's rows with the human's notes
    python agent_mapper/study.py 32693 35-42 --diff ExpertPlus --arms       # arm-path picture + wrist rolls
    python agent_mapper/session.py some_map.zip check 35-42 --diff Expert   # any map file: every reading view of the session


An id means data/topmaps/<id>_*.zip; the song is scored from the map's own audio. In a blind test, seal your own map first.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import session as SE  # noqa: E402
import songscore as SS  # noqa: E402
import tempomap as TM  # noqa: E402

OUT = HERE.parent / "outputs" / "study"


def find(spec: str) -> pathlib.Path:
    """The map file: a zip, an installed map's folder (packed into outputs/study), or the id of a top map."""
    p = pathlib.Path(spec)
    if p.is_dir():
        OUT.mkdir(parents=True, exist_ok=True)
        z = OUT / f"{SS.map_name(p.with_suffix('.zip'))}.zip"
        with zipfile.ZipFile(z, "w") as f:
            for q in sorted(p.iterdir()):
                if q.suffix.lower() in (".dat", ".ogg", ".egg", ".wav"):
                    f.write(q, q.name)
        return z
    if p.is_file():
        return p
    hit = next((HERE.parent / "data" / "topmaps").glob(f"{spec}*.zip"), None)
    if hit is None:
        raise SystemExit(f"no map {spec!r}: give a zip, a map folder, or the id of a map in data/topmaps")
    return hit


class Study(SE.Session):
    def __init__(self, sid: str, diff: str):          # noqa: D107 — a read-only stand-in for a session
        src = find(sid)
        path = pathlib.Path(sid).exists()
        sid = SS.map_name(src) if path else sid
        self.id, self.dir = f"{sid}-{diff}-human", OUT
        OUT.mkdir(parents=True, exist_ok=True)
        self.src, self.diff = src, diff
        self._sc = SS.load(str(src) if path else sid)
        z = zipfile.ZipFile(src)
        info = json.loads(z.read(next(n for n in z.namelist() if n.lower().split("/")[-1] == "info.dat")).decode("utf-8-sig"))
        bpm = info["_beatsPerMinute"]
        g = self._sc["grid"]
        # everything below is in SCORE beats: the mapper's BPM may be double or half the score's (28240: 184 v 92)
        self.k = g["bpm"] / bpm
        self.meta = {"bpm": g["bpm"], "map_bpm": bpm, "song": sid, "phase": g["phase"]}
        self.spb = 60 / g["bpm"]
        self.off = self._sc["grid"]["phase"] / self.spb
        sets = {s["_beatmapCharacteristicName"]: s for s in info["_difficultyBeatmapSets"]}
        row = {b["_difficulty"]: b for b in sets["Standard"]["_difficultyBeatmaps"]}
        have = {b["_difficulty"]: b["_beatmapFilename"] for b in sets["Standard"]["_difficultyBeatmaps"]}
        diff = diff or max(have, key=SE.DIFF_ORDER.index)
        if diff not in have:
            raise SystemExit(f"{src.name} has no Standard {diff}; it has {', '.join(have)}")
        f = have[diff]
        self.meta |= {"njs": row[diff]["_noteJumpMovementSpeed"], "offset": row[diff].get("_noteJumpStartBeatOffset", 0)}
        self.id, self.diff, self.meta["difficulty"], self.step = f"{sid}-{diff}" + ("" if path else "-human"), diff, diff, None
        d = json.loads(z.read(f).decode("utf-8-sig"))
        off = info.get("_songTimeOffset", 0) or 0
        if off:
            print(f"# map has a song offset of {off} (not applied)")
        if "colorNotes" in d:
            notes = [{k: n.get(k, 0) for k in "bxycd"} for n in d["colorNotes"]]
            arcs, chains = d.get("sliders", []), d.get("burstSliders", [])
            bombs = [{k: n.get(k, 0) for k in "bxy"} for n in d.get("bombNotes", [])]
            walls = [{**{k: o.get(k, 0) for k in "bdxywh"}, "fancy": bool(o.get("customData"))} for o in d.get("obstacles", [])]
        else:
            notes = [{"b": n["_time"], "x": n["_lineIndex"], "y": n["_lineLayer"], "c": n["_type"], "d": n["_cutDirection"]}
                     for n in d["_notes"] if n["_type"] in (0, 1)]
            arcs, chains = [], []
            bombs = [{"b": n["_time"], "x": n["_lineIndex"], "y": n["_lineLayer"]} for n in d["_notes"] if n["_type"] == 3]
            walls = [{"b": o["_time"], "d": o["_duration"], "x": o["_lineIndex"], "w": o["_width"], "fancy": bool(o.get("_customData")),
                      "y": o.get("_lineLayer", 0) if o["_type"] == 2 else 2 * (o["_type"] == 1),
                      "h": o.get("_height", 5) if o["_type"] == 2 else 3 if o["_type"] == 1 else 5} for o in d.get("_obstacles", [])]
        # walls placed by mods, or outside the four lanes, are scenery: nobody dodges them
        walls = [o for o in walls if not o.pop("fancy") and 0 <= o["x"] <= 3 and 1 <= o["w"] <= 4 and o["d"] > 0]
        self.clock = TM.beat_clock(d.get("bpmEvents") or [], bpm, g)
        for q in walls:
            q["d"] = self.clock(q["b"] + q["d"]) - self.clock(q["b"])
        for q in [*notes, *arcs, *chains, *bombs, *walls]:
            q["b"] = self.clock(q.get("b", 0))
            if "tb" in q:
                q["tb"] = self.clock(q["tb"])
        self._m = type("M", (), {})()
        self._m.notes, self._m.bpm = sorted(notes, key=lambda n: (n["b"], n["c"])), g["bpm"]
        self._m.dat = {"colorNotes": self._m.notes, "sliders": [{**dict.fromkeys(("c", "b", "x", "y", "d", "tb", "tx", "ty", "tc"), 0), **a} for a in arcs],
                       "burstSliders": [{**dict.fromkeys(("c", "b", "x", "y", "d", "tb", "tx", "ty", "sc"), 0), **a} for a in chains], "bombNotes": bombs, "obstacles": walls,
                       "basicBeatmapEvents": []}

    def addr(self, b: float) -> str:
        """A published map sits a few ms off the score's grid: name the 16th or triplet it means."""
        rel = b - self.off
        q = min((round(rel * d) / d for d in (4, 3, 8, 12)), key=lambda x: abs(x - rel) > .045)
        return super().addr(self.off + q if abs(q - rel) <= .045 else b)

    def map(self):
        return self._m

    def swings(self) -> list[dict]:
        import armpath as AP
        return [{**x, "b": self.clock(x["b"])} for x in AP.swings(self.src, self.diff)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("song")
    ap.add_argument("bars")
    ap.add_argument("--diff", default="ExpertPlus")
    ap.add_argument("--arms", action="store_true")
    ap.add_argument("--sub", type=int, default=4)
    a = ap.parse_args()
    s = Study(a.song, a.diff)
    if a.arms:
        import armpath as AP
        b0, b1 = s.bar_range(a.bars)
        sw = s.swings()
        p = AP.draw(sw, s.off, b0, b1, OUT / f"{s.id}_{b0}-{b1}.png", f"{s.id} bars {b0}-{b1}: arm path")
        print(AP.text(sw, s.off, s.addr, b0, b1) + f"\npicture: {p}")
    else:
        print(SE.view(s, a.bars, a.sub))
    return 0


if __name__ == "__main__":
    sys.exit(main())
