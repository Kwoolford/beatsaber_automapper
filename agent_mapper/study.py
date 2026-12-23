#!/usr/bin/env python
"""STUDY — read a published map with the same views as your own session (score rows, arm path, unanswered sounds).

    python agent_mapper/study.py 32693 35-42 --diff ExpertPlus              # the song's rows with the human's notes
    python agent_mapper/study.py 32693 35-42 --diff ExpertPlus --arms       # arm-path picture + wrist rolls

The map comes from data/topmaps/<id>_*.zip, its song from songscore. In a blind test, seal your own map first.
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


class Study(SE.Session):
    def __init__(self, sid: str, diff: str):          # noqa: D107 — a read-only stand-in for a session
        src = next((HERE.parent / "data" / "topmaps").glob(f"{sid}*.zip"))
        self.id, self.dir = f"{sid}-{diff}-human", OUT
        OUT.mkdir(parents=True, exist_ok=True)
        self.src, self.diff = src, diff
        self._sc = SS.load(sid)
        z = zipfile.ZipFile(src)
        info = json.loads(z.read(next(n for n in z.namelist() if n.lower() == "info.dat")).decode("utf-8-sig"))
        bpm = info["_beatsPerMinute"]
        g = self._sc["grid"]
        # everything below is in SCORE beats: the mapper's BPM may be double or half the score's (28240: 184 v 92)
        self.k = g["bpm"] / bpm
        self.meta = {"bpm": g["bpm"], "map_bpm": bpm, "song": sid}
        self.spb = 60 / g["bpm"]
        self.off = self._sc["grid"]["phase"] / self.spb
        sets = {s["_beatmapCharacteristicName"]: s for s in info["_difficultyBeatmapSets"]}
        f = next(b["_beatmapFilename"] for b in sets["Standard"]["_difficultyBeatmaps"] if b["_difficulty"] == diff)
        d = json.loads(z.read(f).decode("utf-8-sig"))
        off = info.get("_songTimeOffset", 0) or 0
        if off:
            print(f"# map has a song offset of {off} (not applied)")
        if "colorNotes" in d:
            notes = [{k: n.get(k, 0) for k in "bxycd"} for n in d["colorNotes"]]
            arcs, chains = d.get("sliders", []), d.get("burstSliders", [])
        else:
            notes = [{"b": n["_time"], "x": n["_lineIndex"], "y": n["_lineLayer"], "c": n["_type"], "d": n["_cutDirection"]}
                     for n in d["_notes"] if n["_type"] in (0, 1)]
            arcs, chains = [], []
        self.clock = TM.beat_clock(d.get("bpmEvents") or [], bpm, g)
        for q in [*notes, *arcs, *chains]:
            q["b"] = self.clock(q.get("b", 0))
            if "tb" in q:
                q["tb"] = self.clock(q["tb"])
        self._m = type("M", (), {})()
        self._m.notes, self._m.bpm = sorted(notes, key=lambda n: (n["b"], n["c"])), g["bpm"]
        self._m.dat = {"sliders": [{"c": 0, "b": 0, "tb": 0, **a} for a in arcs],
                       "burstSliders": [{"c": 0, "b": 0, **a} for a in chains], "bombNotes": [], "obstacles": []}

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
