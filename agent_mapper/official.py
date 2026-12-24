#!/usr/bin/env python3
"""Read a level that ships inside Beat Saber as an ordinary map zip, so every reading view works on it.

    official.py list                         # the built-in levels of the installed game
    official.py HeavyWeight [--out FILE.zip] # -> data/topmaps/<name>_official.zip (local only, never commit)

The game keeps each built-in level in one UnityFS bundle: five v4 difficulties, one shared light show, a
tempo map and FMOD Vorbis audio. This unpacks a copy with the standard library (the game's file is only
read), writes the notes as v3, and trims the audio so that beat 0 is t = 0. The Vorbis setup headers are
not in the bundle: they come from python-fsb5's published table, read as data (`outputs/cache/vorbis_headers.py`).
Group lighting is kept as the raw `Lightshow.raw.json`; it is not converted.
"""
from __future__ import annotations

import argparse
import ast
import json
import lzma
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import zipfile
import zlib

REPO = pathlib.Path(__file__).resolve().parent.parent
SETTING = REPO / "outputs" / "cache" / "beatsaber_data.txt"          # one line: the game's "Beat Saber_Data" folder
GAME = os.environ.get("BEATSABER_DATA") or (SETTING.read_text().strip() if SETTING.exists() else "")
LEVELS = pathlib.Path(GAME) / "StreamingAssets" / "BeatmapLevelsData"
HEADERS = REPO / "outputs" / "cache" / "vorbis_headers.py"
DIFFS = [("Easy", 1), ("Normal", 3), ("Hard", 5), ("Expert", 7), ("ExpertPlus", 9)]
NJS = {"Easy": 10, "Normal": 10, "Hard": 12, "Expert": 16, "ExpertPlus": 18}   # usual speeds, not the level's own (kept elsewhere in the game); 0 breaks the swing analyzer


def lz4(src: bytes, n: int) -> bytes:
    o, i, end = bytearray(), 0, len(src)

    def more(v):
        nonlocal i
        if v == 15:
            while True:
                b = src[i]
                i += 1
                v += b
                if b != 255:
                    break
        return v
    while i < end:
        tok = src[i]
        i += 1
        lit = more(tok >> 4)
        o += src[i:i + lit]
        i += lit
        if i >= end:
            break
        off = src[i] | src[i + 1] << 8
        i += 2
        m = more(tok & 15) + 4
        s = len(o) - off
        while m > 0:                       # an overlapping match repeats itself
            part = o[s:s + min(m, off)]
            o += part
            m -= len(part)
    if len(o) != n:
        raise ValueError(f"lz4 gave {len(o)} bytes, expected {n}")
    return bytes(o)


def _block(b: bytes, n: int, flags: int) -> bytes:
    kind = flags & 63
    if kind == 0:
        return b
    if kind in (2, 3):
        return lz4(b, n)
    p, d = b[0], struct.unpack("<I", b[1:5])[0]
    return lzma.decompress(b[5:], lzma.FORMAT_RAW, filters=[
        {"id": lzma.FILTER_LZMA1, "dict_size": d, "lc": p % 9, "lp": p // 9 % 5, "pb": p // 45}])[:n]


def unpack(path: pathlib.Path) -> dict[str, bytes]:
    f = path.read_bytes()
    i = 0

    def cstr():
        nonlocal i
        e = f.index(b"\0", i)
        s = f[i:e]
        i = e + 1
        return s
    if cstr() != b"UnityFS":
        raise ValueError(f"{path} is not a UnityFS bundle")
    ver = struct.unpack(">I", f[i:i + 4])[0]
    i += 4
    cstr(), cstr()
    _, ci, ui, fl = struct.unpack(">qIII", f[i:i + 20])
    i += 20
    if ver >= 7:
        i = (i + 15) & ~15
    if fl & 0x80:
        info = f[len(f) - ci:]
    else:
        info = f[i:i + ci]
        i += ci
    if fl & 0x200:
        i = (i + 15) & ~15
    info, p, data = _block(info, ui, fl), 16, []
    n = struct.unpack(">I", info[p:p + 4])[0]
    p += 4
    for _ in range(n):
        u, c, g = struct.unpack(">IIH", info[p:p + 10])
        p += 10
        data.append(_block(f[i:i + c], u, g))
        i += c
    blob, out = b"".join(data), {}
    n = struct.unpack(">I", info[p:p + 4])[0]
    p += 4
    for _ in range(n):
        off, size, _g = struct.unpack(">qqI", info[p:p + 20])
        p += 20
        e = info.index(b"\0", p)
        out[info[p:e].decode()] = blob[off:off + size]
        p = e + 1
    return out


def texts(blob: bytes) -> dict[str, dict]:
    """The gzipped JSON assets, by asset name."""
    out = {}
    for m in re.finditer(b"\x1f\x8b\x08", blob):
        try:
            x = json.loads(zlib.decompressobj(31).decompress(blob[m.start():]))
        except (zlib.error, ValueError):
            continue
        nm = re.findall(rb"[A-Za-z0-9_]+\.(?:beatmap|audio|lightshow)", blob[max(0, m.start() - 80):m.start()])
        out[nm[-1].decode() if nm else f"asset{m.start()}"] = x
    return out


# ------------------------------------------------------------------------------- audio
def _crc_table():
    t = []
    for k in range(256):
        r = k << 24
        for _ in range(8):
            r = (r << 1 ^ 0x04C11DB7 if r & 0x80000000 else r << 1) & 0xFFFFFFFF
        t.append(r)
    return t


_T = _crc_table()


def _page(packets: list[bytes], granule: int, seq: int, flag: int) -> bytes:
    lace = b"".join(bytes([255]) * (len(p) // 255) + bytes([len(p) % 255]) for p in packets)
    if len(lace) > 255:
        raise ValueError("ogg page too long")
    head = struct.pack("<4sBBqIII", b"OggS", 0, flag, granule, 1, seq, 0) + bytes([len(lace)]) + lace
    pg, crc = head + b"".join(packets), 0
    for b in pg:
        crc = (crc << 8 & 0xFFFFFFFF) ^ _T[crc >> 24 ^ b]
    return pg[:22] + struct.pack("<I", crc) + pg[26:]


def fsb_to_ogg(d: bytes) -> bytes:
    sig, ver, n, shdr, names, _size, mode = struct.unpack("<4sIIIIII", d[:28])
    if sig != b"FSB5" or n != 1 or mode != 15:
        raise ValueError(f"unsupported audio bank {sig} v{ver}, {n} samples, mode {mode}")
    p = 60 if ver == 1 else 64
    start = p + shdr + names
    h = struct.unpack("<Q", d[p:p + 8])[0]
    rate = {1: 8000, 2: 11000, 3: 11025, 4: 16000, 5: 22050, 6: 24000, 7: 32000, 8: 44100, 9: 48000}[h >> 1 & 15]
    ch, samples, more, p, crc = (h >> 5 & 3) + 1, h >> 34, h & 1, p + 8, None
    while more:
        w = struct.unpack("<I", d[p:p + 4])[0]
        more, size, kind = w & 1, w >> 1 & 0xFFFFFF, w >> 25
        if kind == 11:
            crc = struct.unpack("<I", d[p + 4:p + 8])[0]
        p += 4 + size
    if not HEADERS.exists():
        raise SystemExit(f"missing {HEADERS}: save python-fsb5's fsb5/vorbis_headers.py there (it is read as data, not run)")
    table = next(s.value for s in ast.parse(HEADERS.read_text()).body
                 if isinstance(s, ast.Assign) and s.targets[0].id == "lookup")
    setup = next((ast.literal_eval(v) for k, v in zip(table.keys, table.values) if ast.literal_eval(k) == crc), None)
    if setup is None:
        raise ValueError(f"no Vorbis setup header for {crc}")
    ident = b"\x01vorbis" + struct.pack("<IBIiiiBB", 0, ch, rate, 0, 0, 0, 0xB8, 1)     # blocks of 256 and 2048
    note = b"\x03vorbis" + struct.pack("<I", 4) + b"fsb5" + struct.pack("<I", 0) + b"\x01"
    out, seq = [_page([ident], 0, 0, 2), _page([note], 0, 1, 0)], 2
    # the setup header can span more than one page's 255 segments: 64 kB is the limit, it is far below that
    out.append(_page([setup], 0, seq, 0))
    seq, i, buf, segs = 3, start, [], 0
    while i + 2 <= len(d):
        size = struct.unpack("<H", d[i:i + 2])[0]
        if size == 0:
            break
        pk = d[i + 2:i + 2 + size]
        i += 2 + size
        need = size // 255 + 1
        if segs + need > 255 or len(buf) >= 40:
            out.append(_page(buf, -1, seq, 0))
            seq, buf, segs = seq + 1, [], 0
        buf.append(pk)
        segs += need
    out.append(_page(buf, samples, seq, 4))
    return b"".join(out)


# ------------------------------------------------------------------------------- notes
def v3(d: dict) -> dict:
    """v4 (objects point into tables, zero fields left out) as v3."""
    N, g = d["colorNotesData"], lambda o, k: o.get(k, 0)

    def note(k):
        return N[k] if N else {}
    out = {"version": "3.3.0", "bpmEvents": [], "rotationEvents": [], "basicBeatmapEvents": [], "colorBoostBeatmapEvents": [],
           "colorNotes": [], "bombNotes": [], "obstacles": [], "sliders": [], "burstSliders": []}
    for o in d["colorNotes"]:
        n = note(g(o, "i"))
        out["colorNotes"].append({"b": g(o, "b"), "x": g(n, "x"), "y": g(n, "y"), "c": g(n, "c"), "d": g(n, "d"), "a": g(n, "a")})
    for o in d["bombNotes"]:
        n = d["bombNotesData"][g(o, "i")]
        out["bombNotes"].append({"b": g(o, "b"), "x": g(n, "x"), "y": g(n, "y")})
    for o in d["obstacles"]:
        n = d["obstaclesData"][g(o, "i")]
        out["obstacles"].append({"b": g(o, "b"), "d": g(n, "d"), "x": g(n, "x"), "y": g(n, "y"), "w": g(n, "w"), "h": g(n, "h")})
    for o in d["arcs"]:
        a, b, s = note(g(o, "hi")), note(g(o, "ti")), d["arcsData"][g(o, "ai")]
        out["sliders"].append({"b": g(o, "hb"), "tb": g(o, "tb"), "c": g(a, "c"), "x": g(a, "x"), "y": g(a, "y"), "d": g(a, "d"),
                               "mu": g(s, "m"), "tx": g(b, "x"), "ty": g(b, "y"), "tc": g(b, "d"), "tmu": g(s, "tm"), "m": g(s, "a")})
    for o in d["chains"]:
        a, s = note(g(o, "i")), d["chainsData"][g(o, "ci")]
        out["burstSliders"].append({"b": g(o, "hb"), "tb": g(o, "tb"), "c": g(a, "c"), "x": g(a, "x"), "y": g(a, "y"), "d": g(a, "d"),
                                    "tx": g(s, "ex"), "ty": g(s, "ey"), "sc": g(s, "c"), "s": g(s, "s")})
    return out


def tempo(a: dict) -> tuple[float, float]:
    """(BPM, seconds of beat 0) of the longest region; refuses a song whose tempo really moves."""
    fr, best, rows = a["songFrequency"], None, []
    for r in a["bpmData"]:
        beats, sec = r["eb"] - r.get("sb", 0), (r["ei"] - r.get("si", 0)) / fr
        if beats > 0 and sec > 0:
            rows.append((sec, 60 * beats / sec, r.get("si", 0) / fr - r.get("sb", 0) * sec / beats))
    best = max(rows)
    odd = [r for r in rows if abs(r[1] - best[1]) > 0.5 and r[0] > 4]
    if odd:
        raise SystemExit(f"tempo changes ({[(round(s, 1), round(b, 2)) for s, b, _ in rows]}): not supported yet")
    return round(best[1], 3), best[2]


def build(name: str, out: pathlib.Path | None) -> pathlib.Path:
    src = next((p for p in LEVELS.iterdir() if p.name.lower() == name.lower()), None)
    if src is None:
        raise SystemExit(f"no built-in level {name!r}: see `official.py list`")
    files = unpack(src)
    tx = texts(next(v for k, v in files.items() if not k.endswith(".resource")))
    audio = fsb_to_ogg(next(v for k, v in files.items() if k.endswith(".resource")))
    bpm, zero = tempo(next(v for k, v in tx.items() if k.endswith(".audio")))
    with tempfile.TemporaryDirectory(dir=REPO / "outputs" / "cache") as td:
        import numpy as np
        import soundfile as sf
        raw, wav, egg = (pathlib.Path(td) / x for x in ("raw.ogg", "raw.wav", "song.ogg"))
        raw.write_bytes(audio)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", raw, wav], check=True)
        y, sr = sf.read(wav, dtype="float32", always_2d=True)
        cut = round(zero * sr)
        y = y[cut:] if cut >= 0 else np.concatenate([np.zeros((-cut, y.shape[1]), "float32"), y])
        with sf.SoundFile(egg, "w", sr, y.shape[1], format="OGG", subtype="VORBIS") as fh:
            for k in range(0, len(y), sr):          # libsndfile can crash on one huge Vorbis write
                fh.write(y[k:k + sr])
        song = egg.read_bytes()
    maps, dats = [], {}
    for diff, rank in DIFFS:
        k = next((k for k in tx if k.lower().endswith(f"{diff.lower()}.beatmap")
                  and not (diff == "Expert" and "expertplus" in k.lower())), None)
        if k:
            dats[f"{diff}Standard.dat"] = json.dumps(v3(tx[k]))
            maps.append({"_difficulty": diff, "_difficultyRank": rank, "_beatmapFilename": f"{diff}Standard.dat",
                         "_noteJumpMovementSpeed": NJS[diff], "_noteJumpStartBeatOffset": 0})
    info = {"_version": "2.0.0", "_songName": src.name, "_songSubName": "", "_songAuthorName": "", "_levelAuthorName": "official",
            "_beatsPerMinute": bpm, "_songTimeOffset": 0, "_previewStartTime": 12, "_previewDuration": 10, "_songFilename": "song.egg",
            "_coverImageFilename": "", "_environmentName": "DefaultEnvironment",
            "_difficultyBeatmapSets": [{"_beatmapCharacteristicName": "Standard", "_difficultyBeatmaps": maps}]}
    out = out or REPO / "data" / "topmaps" / f"{src.name}_official.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("Info.dat", json.dumps(info))
        z.writestr("song.egg", song)
        for k, v in dats.items():
            z.writestr(k, v)
        for k, v in tx.items():
            if k.endswith(".lightshow"):
                z.writestr("Lightshow.raw.json", json.dumps(v))
                break
    print(f"{out}  {bpm} BPM, beat 0 was at {zero:.4f} s (trimmed), {', '.join(m['_difficulty'] for m in maps)}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--out", type=pathlib.Path)
    a = ap.parse_args()
    if not GAME or not LEVELS.is_dir():
        raise SystemExit(f'set BEATSABER_DATA to the game\'s "Beat Saber_Data" folder, or write its path into {SETTING}')
    if a.name == "list":
        print(" ".join(sorted(p.name for p in LEVELS.iterdir() if p.is_file())))
    else:
        build(a.name, a.out)


if __name__ == "__main__":
    sys.exit(main())
