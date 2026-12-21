#!/usr/bin/env python
"""PLAYVIEW: the map as the player sees it, in motion, with the song's lanes under it.

Every other view is text or a flat grid. This one puts the notes on the track at the map's own
NJS and jump distance, so reading problems (a note hidden behind another, a jump that arrives
with no time to read it, a dead section) can be SEEN.

    playview.py <map.zip> --bars 33-36 --out sheet.png     contact sheet: one frame per beat
    playview.py <map.zip> --bars 33-40 --out clip.mp4      video with the song's audio
    playview.py <map.zip> --out full.mp4                   the whole song

Red = left hand, blue = right hand. An arrow points the way the cut travels; a dot is any cut.
Under the track: 2 bars of kick/snare/vocal/onset lanes, the two hands, and a playhead.
⚠️It is a camera, not a judge: the saber path, haptics and height are not modelled.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import subprocess
import sys
import zipfile

from PIL import Image, ImageDraw, ImageFont

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "agent_mapper"))
sys.path.insert(0, str(REPO / "src"))
import score as S  # noqa: E402

W, H, TRACK_H = 960, 640, 480
FOCAL, EYE_Y, EYE_BACK = 520.0, 1.65, 1.1        # px, metres, metres behind the hit plane
LANE, ROWS, SIZE = 0.6, (0.75, 1.3, 1.85), 0.45  # metres
RED, BLUE = (222, 60, 66), (58, 130, 246)
BG, GRID, INK, DIM = (14, 15, 20), (44, 48, 60), (232, 234, 240), (130, 136, 150)
ANGLE = {0: 0, 1: 180, 2: 270, 3: 90, 4: 315, 5: 45, 6: 225, 7: 135}  # clockwise from up
PAST = 0.12                                      # s a note stays visible after its hit time


def jump(map_path: pathlib.Path, difficulty: str, bpm: float) -> tuple[float, float]:
    """(NJS, half-jump seconds) by the game's own rule: halve 4 beats until the jump is < 18 m."""
    njs, off = 16.0, 0.0
    with zipfile.ZipFile(map_path) as zf:
        n = next(n for n in zf.namelist() if n.split("/")[-1].lower() == "info.dat")
        meta = json.loads(zf.read(n).decode("utf-8-sig"))
    for group in meta.get("_difficultyBeatmapSets", []):
        for d in group.get("_difficultyBeatmaps", []):
            if d["_beatmapFilename"].lower() == f"{difficulty}standard.dat".lower():
                njs = float(d.get("_noteJumpMovementSpeed") or 16.0)
                off = float(d.get("_noteJumpStartBeatOffset") or 0.0)
    beat, half = 60.0 / bpm, 4.0
    while njs * beat * half > 17.999:
        half /= 2
    return njs, max(half + off, 0.25) * beat


def project(x: float, y: float, z: float) -> tuple[float, float]:
    s = FOCAL / (z + EYE_BACK)
    return W / 2 + x * s, 215 + (EYE_Y - y) * s


def quad(cx, cy, z, half_w, deg, local):
    """Project points given in the note's own frame, rotated clockwise by deg."""
    a = math.radians(deg)
    return [project(cx + half_w * (u * math.cos(a) + v * math.sin(a)),
                    cy + half_w * (v * math.cos(a) - u * math.sin(a)), z) for u, v in local]


class View:
    def __init__(self, map_path: pathlib.Path, song: str | None):
        self.m = S.load_map(map_path)
        sid, self.audio, self.how = S.resolve_song(song, map_path)
        self.song = S.load_song(sid, self.audio)
        self.spb = 60.0 / self.m.bpm
        self.njs, self.half = jump(map_path, self.m.difficulty, self.m.bpm)
        self.notes = [(self.t(n.beat), n) for n in self.m.notes]
        self.walls = [(self.t(w["b"]), self.t(w["b"] + w["d"]), w) for w in self.m.walls]
        self.bombs = [(self.t(b["b"]), b) for b in self.m.bombs]
        self.lanes = self._lanes()
        self.font = ImageFont.load_default(15)
        self.small = ImageFont.load_default(12)

    def t(self, beat: float) -> float:
        return beat * self.spb + self.m.offset

    def _lanes(self) -> dict[str, list[float]]:
        hits = (self.song.perc or {}).get("hits", [])
        vox = (self.song.melody or {}).get("stems", {}).get("vocals", [])
        on = [] if self.song.onsets is None else [float(x) for x in self.song.onsets]
        return {"kick": [h["t"] for h in hits if h["piece"] == "kick"],
                "snare": [h["t"] for h in hits if h["piece"] == "snare"],
                "vocal": [n["t"] for n in vox], "onset": on}

    def frame(self, now: float) -> Image.Image:
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        far = self.njs * self.half
        for i in range(5):
            x = (i - 2) * LANE
            d.line([project(x, 0, 0), project(x, 0, far)], fill=GRID, width=2)
        b0 = math.ceil((now - self.m.offset) / self.spb)
        for b in range(b0, b0 + 12):
            z = (self.t(b) - now) * self.njs
            if 0 <= z <= far:
                d.line([project(-1.2, 0, z), project(1.2, 0, z)],
                       fill=DIM if b % 4 == 0 else GRID, width=2)
        for t0, t1, w in self.walls:
            if t1 > now and t0 < now + self.half:
                z = max((t0 - now) * self.njs, 0)
                x0 = (w["x"] - 2) * LANE
                d.rectangle([project(x0, 2.2, z), project(x0 + w["w"] * LANE, 0, z)],
                            outline=(190, 90, 200), width=3)
        for t, b in sorted(self.bombs, key=lambda q: -q[0]):
            if now <= t <= now + self.half:
                z = (t - now) * self.njs
                cx, cy = project((b["x"] - 1.5) * LANE, ROWS[b["y"]], z)
                r = 0.18 * FOCAL / (z + EYE_BACK)
                d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(90, 92, 100), outline=INK)
        # far notes first, so a near note hides what it would really hide
        for t, n in reversed(self.notes):
            if not now - PAST <= t <= now + self.half:
                continue
            z = max((t - now) * self.njs, -0.4)
            cx, cy = (n.x - 1.5) * LANE, ROWS[min(max(n.y, 0), 2)]
            deg = ANGLE.get(n.direction, 0)
            k = 1.0 - 0.45 * max(z, 0) / far
            col = tuple(int(c * k) for c in (RED if n.color == 0 else BLUE))
            box = quad(cx, cy, z, SIZE / 2, deg, [(-1, -1), (1, -1), (1, 1), (-1, 1)])
            d.polygon(box, fill=col, outline=INK if t >= now else DIM)
            if n.direction == 8:
                (px, py), r = project(cx, cy, z), 0.07 * FOCAL / (z + EYE_BACK)
                d.ellipse([px - r, py - r, px + r, py + r], fill=INK)
            else:
                d.polygon(quad(cx, cy, z, SIZE / 2, deg,
                               [(0, .75), (.65, -.1), (.22, -.1), (.22, -.7),
                                (-.22, -.7), (-.22, -.1), (-.65, -.1)]), fill=INK)
        self._strip(d, now)
        beat = (now - self.m.offset) / self.spb
        bar = int(beat // 4)
        d.text((12, 10), f"bar {bar + 1}.{int(beat % 4) + 1}   {int(now // 60)}:{now % 60:05.2f}",
               font=self.font, fill=INK)
        d.text((12, 30), f"NJS {self.njs:g}   {self.half * 1000:.0f} ms to read",
               font=self.small, fill=DIM)
        return im

    def _strip(self, d: ImageDraw.ImageDraw, now: float) -> None:
        span, left = 8 * self.spb, 70
        t0 = now - span * 0.25
        px = lambda t: left + (t - t0) / span * (W - left - 10)  # noqa: E731
        d.rectangle([0, TRACK_H, W, H], fill=(20, 22, 29))
        b = math.ceil((t0 - self.m.offset) / self.spb)
        while self.t(b) < t0 + span:
            d.line([px(self.t(b)), TRACK_H + 4, px(self.t(b)), H - 4],
                   fill=DIM if b % 4 == 0 else GRID)
            b += 1
        rows = [(k, v, DIM if k == "onset" else (240, 190, 80)) for k, v in self.lanes.items()]
        rows += [("left", [t for t, n in self.notes if n.color == 0], RED),
                 ("right", [t for t, n in self.notes if n.color == 1], BLUE)]
        for i, (name, ts, col) in enumerate(rows):
            y = TRACK_H + 16 + i * 25
            d.text((8, y - 8), name if ts else f"{name} –", font=self.small, fill=DIM)
            for t in ts:
                if t0 <= t <= t0 + span:
                    d.rectangle([px(t) - 3, y - 8, px(t) + 3, y + 8], fill=col)
        d.line([px(now), TRACK_H, px(now), H], fill=INK, width=2)


def sheet(v: View, t0: float, t1: float, out: pathlib.Path, step: float, cols: int = 4) -> None:
    # just before each beat, so the note on the beat is still in front of the player
    ts = [t0 + i * step - 0.06 for i in range(max(1, round((t1 - t0) / step)))]
    if len(ts) > 48:
        sys.exit(f"{len(ts)} frames will not be readable: ask for 12 bars or fewer, or raise --every")
    w, h = 640, 640 * H // W
    im = Image.new("RGB", (cols * w, math.ceil(len(ts) / cols) * h), BG)
    for i, t in enumerate(ts):
        im.paste(v.frame(t).resize((w, h), Image.LANCZOS), (i % cols * w, i // cols * h))
    im.save(out)


def video(v: View, t0: float, t1: float, out: pathlib.Path, fps: int) -> None:
    if v.audio is None:
        sys.exit("no audio for this song: pass --song <audio path>")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}",
           "-i", str(v.audio), "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "21", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(int((t1 - t0) * fps)):
        p.stdin.write(v.frame(t0 + i / fps).tobytes())
    p.stdin.close()
    if p.wait():
        sys.exit("ffmpeg failed")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("map", type=pathlib.Path)
    ap.add_argument("--song", help="song id or audio path (default: worked out from the map)")
    ap.add_argument("--bars", help="1-based, inclusive, as in score.py: 33-36")
    ap.add_argument("--out", type=pathlib.Path, required=True, help=".png = sheet, .mp4 = video")
    ap.add_argument("--every", type=float, default=1.0, help="sheet: beats between frames")
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()
    v = View(a.map, a.song)
    if a.bars:
        lo, _, hi = a.bars.partition("-")
        t0, t1 = v.t((int(lo) - 1) * 4), v.t(int(hi or lo) * 4)
    else:
        t0, t1 = 0.0, v.notes[-1][0] + 2.0
    t0 = max(t0, 0.0)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.suffix == ".mp4":
        video(v, t0, t1, a.out, a.fps)
    else:
        sheet(v, t0, t1, a.out, a.every * v.spb)
    print(f"{a.out}  song {v.song.sid} ({v.how})  NJS {v.njs:g}  {v.half * 1000:.0f} ms to read")
    if v.song.missing:
        print("⚠️ missing:", ", ".join(v.song.missing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
