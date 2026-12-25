#!/usr/bin/env python
"""EAR TRUTH: small made-up songs whose every sound is known, to test the listening (docs/AUDIO_UPGRADE_PLAN.md).

    python agent_mapper/ear_truth.py            # writes outputs/ears/truth/<song>.wav, <song>.json and one solo file per part

Four unlike arrangements (band, electronic, acoustic with triplets, orchestral with a tempo change). Each has parts that enter and
leave, accents, rests, a change of rate, and a known role per section. They are rendered with fluidsynth and a General MIDI sound font.
This is test material for the ears. It has nothing to do with placing notes in a map.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
OUT = REPO / "outputs" / "ears" / "truth"
FONT = "/usr/share/sounds/sf2/FluidR3_GM.sf2"
SR = 44100
MINOR = [0, 2, 3, 5, 7, 8, 10]


def deg(root: int, d: int) -> int:
    return root + 12 * (d // 7) + MINOR[d % 7]


class Song:
    def __init__(self, name: str, bpm, bars: int, seed: int):
        self.name, self.bars, self.rng = name, bars, np.random.default_rng(seed)
        self.beats = np.concatenate([[0.0], np.cumsum([60 / (bpm(b // 4) if callable(bpm) else bpm) for b in range(bars * 4 + 8)])]) + 0.5
        self.parts: dict[str, dict] = {}
        self.sections: list[dict] = []

    def t(self, bar: int, beat: float) -> float:
        return float(np.interp(bar * 4 + beat, np.arange(len(self.beats)), self.beats))

    def part(self, name: str, program: int, gain: float, pan: float = 0.0, drum: bool = False):
        self.parts[name] = {"program": program, "gain": gain, "pan": pan, "drum": drum, "notes": []}

    def hit(self, part: str, bar: int, beat: float, pitches, vel: int, length: float):
        t = self.t(bar, beat) + float(self.rng.normal(0, .004))
        d = self.t(bar, beat + length) - self.t(bar, beat)
        self.parts[part]["notes"].append([round(t, 4), round(d * .95, 4), [pitches] if isinstance(pitches, int) else list(pitches), int(np.clip(vel, 1, 127))])

    def section(self, a: int, b: int, **roles):
        self.sections.append({"bars": [a, b], "t": [self.t(a, 0), self.t(b, 0)], "roles": roles})


def kit(s: Song, a: int, b: int, name="kit", hat=.5, kick=(0, 2), snare=(1, 3), vel=105):
    for bar in range(a, b):
        for k in kick:
            s.hit(name, bar, k, 36, vel, .25)
        for k in snare:
            s.hit(name, bar, k, 38, vel, .25)
        for i in range(int(4 / hat)):
            s.hit(name, bar, i * hat, 42, 62 if i % 2 else 78, .1)


def band() -> Song:
    s = Song("band", 123, 20, 1)
    s.part("kit", 0, 1.0, drum=True); s.part("bass", 34, .8); s.part("strum", 30, .55, -.5); s.part("solo", 29, .7, .3); s.part("keys", 4, .5, .2)
    roots = [0, 5, 3, 4]
    for bar in range(0, 4):
        for i, d in enumerate([0, 2, 4, 2]):
            s.hit("keys", bar, i, [deg(64, d + roots[bar % 4])], 80, .9)
    for bar in range(4, 20):
        r = deg(40, roots[bar % 4])
        if bar not in (11, 15):
            kit(s, bar, bar + 1)
            for i in range(8):
                s.hit("bass", bar, i * .5, r - 12 if r > 47 else r, 90, .45)
        if bar < 11 or bar >= 16:            # plain down-up strumming, accents on 1 and 3
            for i in range(8):
                s.hit("strum", bar, i * .5, [r, r + 7, r + 12], 118 if i % 4 == 0 else 58, .45)
    for bar in range(8, 11):                 # a held melody, then a run alone, then the run over the band
        for i, (b, l) in enumerate([(0, 1.5), (1.5, .5), (2, 1), (3, 1)]):
            s.hit("solo", bar, b, deg(64, [4, 5, 7, 4][i] + bar % 3), 105, l)
    for bar in (11, 15, 16, 17, 18, 19):
        for i in range(16):
            s.hit("solo", bar, i * .25, deg(64, [0, 2, 4, 7][i % 4] + (i // 4)), 118 if i % 4 == 0 else 92, .22)
    s.section(0, 4, keys="lead"); s.section(4, 8, strum="lead", kit="drive", bass="support"); s.section(8, 11, solo="lead", kit="drive", strum="support", bass="support")
    s.section(11, 12, solo="lead"); s.section(12, 15, kit="lead", bass="support"); s.section(15, 16, solo="lead"); s.section(16, 20, solo="lead", kit="drive", strum="support", bass="support")
    return s


def electronic() -> Song:
    s = Song("electronic", 128, 20, 2)
    s.part("kit", 0, 1.0, drum=True); s.part("bass", 38, .8); s.part("arp", 81, .45, .4); s.part("pad", 89, .5); s.part("pluck", 11, .8, -.4)
    roots = [0, 5, 2, 6]
    for bar in range(20):
        r = roots[(bar // 2) % 4]
        if bar % 2 == 0:
            s.hit("pad", bar, 0, [deg(57, r), deg(57, r + 2), deg(57, r + 4)], 75, 8)
        if 4 <= bar < 8 or bar >= 12:
            kit(s, bar, bar + 1, kick=(0, 1, 2, 3), snare=(1, 3))
            for i in range(4):
                s.hit("bass", bar, i + .5, deg(33, r), 105, .4)
        if bar < 8:
            for b in (0, .75, 1.5, 2.5, 3):
                s.hit("pluck", bar, b, deg(69, r + int(b * 2) % 5), 100, .3)
        if bar >= 10:                       # 8ths for two bars, then 16ths
            n = 8 if bar < 12 else 16
            for i in range(n):
                s.hit("arp", bar, i * 4 / n, deg(69, r + [0, 2, 4, 2][i % 4]), 112 if i % 4 == 0 else 80, 3.6 / n)
    s.section(0, 4, pluck="lead", pad="background"); s.section(4, 8, pluck="lead", kit="drive", bass="support", pad="background")
    s.section(8, 10, pad="lead"); s.section(10, 12, arp="lead", pad="background"); s.section(12, 20, arp="lead", kit="drive", bass="support", pad="background")
    return s


def acoustic() -> Song:
    s = Song("acoustic", 96, 16, 3)
    s.part("kit", 0, .7, drum=True); s.part("guitar", 25, .8, -.3); s.part("piano", 0, .7, .3); s.part("tune", 73, .8); s.part("bass", 32, .8)
    roots = [0, 3, 4, 0]
    for bar in range(16):
        r = roots[bar % 4]
        if bar < 12:
            for b, v in ((0, 112), (1, 70), (1.5, 60), (2, 105), (2.5, 55), (3, 70), (3.5, 60)):
                s.hit("guitar", bar, b, [deg(45, r), deg(52, r), deg(57, r + 2)], v, .45)
        if bar >= 4:
            s.hit("bass", bar, 0, deg(33, r), 95, 1.8); s.hit("bass", bar, 2, deg(33, r + 4), 85, 1.8)
            if bar < 12:
                kit(s, bar, bar + 1, hat=1, vel=85)
        if 4 <= bar < 12:
            for b, l, d in ((0, 1, 4), (1, .5, 5), (1.5, .5, 4), (2, 2, 2)):
                s.hit("tune", bar, b, deg(69, r + d), 100, l)
        if bar >= 12:                       # triplets
            for i in range(12):
                s.hit("piano", bar, i / 3, deg(60, r + [0, 2, 4][i % 3] + i // 6), 110 if i % 3 == 0 else 72, .3)
    s.section(0, 4, guitar="lead"); s.section(4, 12, tune="lead", guitar="support", kit="drive", bass="support"); s.section(12, 16, piano="lead", bass="support")
    return s


def orchestral() -> Song:
    s = Song("orchestral", lambda bar: 92 if bar < 8 else 120, 18, 4)
    s.part("strings", 48, .7, -.3); s.part("pizz", 45, .9, .3); s.part("horn", 60, .8); s.part("bells", 9, .6, .5); s.part("timpani", 47, 1.0)
    roots = [0, 5, 3, 4]
    for bar in range(18):
        r = roots[bar % 4]
        if bar >= 4:
            s.hit("strings", bar, 0, [deg(50, r), deg(57, r + 2), deg(62, r + 4)], 70 + 3 * min(bar, 12), 3.9)
        if bar < 8 or bar >= 14:
            for i in range(4 if bar < 4 else 8):
                n = 4 if bar < 4 else 8
                s.hit("pizz", bar, i * 4 / n, deg(57, r + [0, 4, 2, 4][i % 4]), 105, .3)
        if 6 <= bar < 14:
            for b, l, d in ((0, 2, 0), (2, 1, 2), (3, 1, 4)):
                s.hit("horn", bar, b, deg(57, r + d), 112, l)
        if bar >= 8:
            for b in (0, 2, 3, 3.5):
                s.hit("timpani", bar, b, deg(38, 0), 115, .5)
        if bar >= 10:
            for b in (1, 1.5, 3):
                s.hit("bells", bar, b, deg(81, r + int(b * 2)), 95, .5)
    s.section(0, 4, pizz="lead"); s.section(4, 6, pizz="lead", strings="background"); s.section(6, 8, horn="lead", pizz="support", strings="background")
    s.section(8, 14, horn="lead", timpani="drive", strings="background", bells="answer"); s.section(14, 18, pizz="lead", timpani="drive", strings="background", bells="answer")
    return s


def render(s: Song) -> None:
    import pretty_midi
    import soundfile as sf
    OUT.mkdir(parents=True, exist_ok=True)
    n = int((s.t(s.bars, 0) + 1.5) * SR)
    mix, solos = np.zeros((n, 2)), {}
    for name, p in s.parts.items():
        pm = pretty_midi.PrettyMIDI()
        ins = pretty_midi.Instrument(p["program"], is_drum=p["drum"])
        for t, d, pitches, v in p["notes"]:
            ins.notes += [pretty_midi.Note(v, q, t, t + d) for q in pitches]
        pm.instruments.append(ins)
        with tempfile.TemporaryDirectory(dir=OUT) as td:
            pm.write(f"{td}/a.mid")
            subprocess.run(["fluidsynth", "-ni", "-q", "-g", "0.7", "-r", str(SR), "-F", f"{td}/a.wav", FONT, f"{td}/a.mid"], check=True, capture_output=True)
            y, _ = sf.read(f"{td}/a.wav", always_2d=True)
        y = np.pad(y, ((0, max(0, n - len(y))), (0, 0)))[:n]
        mono = y.mean(1)
        loud = np.sqrt(np.mean(mono[np.abs(mono) > 1e-3] ** 2)) + 1e-9
        g = p["gain"] * .1 / loud
        a = (p["pan"] + 1) * np.pi / 4
        solos[name] = np.stack([mono * g * np.cos(a) * 1.41, mono * g * np.sin(a) * 1.41], 1)
        mix += solos[name]
    k = .95 / np.abs(mix).max()
    sf.write(OUT / f"{s.name}.wav", mix * k, SR)
    np.savez_compressed(OUT / f"{s.name}_solo.npz", **{a: (b.mean(1) * k).astype("float32")[::2] for a, b in solos.items()})
    (OUT / f"{s.name}.json").write_text(json.dumps({"name": s.name, "beats": [round(float(b), 4) for b in s.beats[:s.bars * 4 + 1]], "sections": s.sections,
                                                    "parts": {a: {"notes": sorted(b["notes"])} for a, b in s.parts.items()}}))
    print(s.name, f"{n / SR:.0f}s", {a: len(b["notes"]) for a, b in s.parts.items()})


HELD_OUT = {p for p in range(112) if p % 5 == 2}        # programs the judge never hears while it learns


def wild(i: int, test: bool = False) -> Song:
    """A random arrangement of random instruments: rates, accents, chords, rests and entries all drawn by lot."""
    rng = np.random.default_rng(1000 + i)
    s = Song(f"wild{'T' if test else ''}{i}", float(rng.uniform(80, 170)), int(rng.integers(12, 20)), 500 + i)
    pool = [p for p in range(112) if (p in HELD_OUT) == test]
    n = int(rng.integers(3, 6))
    if rng.random() < .75:
        s.part("kit", 0, float(rng.uniform(.6, 1.1)), drum=True)
        a = int(rng.integers(0, 5))
        for bar in range(a, s.bars):
            if rng.random() < .9:
                kit(s, bar, bar + 1, hat=float(rng.choice([.25, .5, 1])), vel=int(rng.integers(80, 120)))
    for j in range(n):
        prog, base = int(rng.choice(pool)), int(rng.choice([33, 40, 52, 57, 64, 69]))
        name = f"p{j}_{prog}"
        s.part(name, prog, float(rng.uniform(.3, 1.0)), float(rng.uniform(-.7, .7)))
        chord = rng.random() < .35
        bar = int(rng.integers(0, 6)) if j else 0
        while bar < s.bars:
            span, step = int(rng.integers(2, 5)), float(rng.choice([.25, 1 / 3, .5, .5, 1, 2, 4]))
            fig, acc, legato = rng.integers(0, 8, 8), int(rng.choice([2, 3, 4])), float(rng.uniform(.4, 1.0))
            skip = rng.random(16) < .2
            for b in range(bar, min(bar + span, s.bars)):
                for q in range(int(round(4 / step))):
                    if not skip[q % 16]:
                        d = deg(base, int(fig[q % 8]) + b % 3)
                        s.hit(name, b, q * step, [d, d + 7, d + 12] if chord else d, int(rng.normal(108 if q % acc == 0 else 75, 6)), step * legato)
            bar += span + int(rng.choice([0, 0, 1, 2]))
    return s


if __name__ == "__main__":
    if sys.argv[1:2] == ["wild"]:
        for i in range(int(sys.argv[2])):
            render(wild(i))
        for i in range(int(sys.argv[3])):
            render(wild(100 + i, test=True))
        raise SystemExit
    for f in (band, electronic, acoustic, orchestral):
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]:
            render(f())
