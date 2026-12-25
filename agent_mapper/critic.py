#!/usr/bin/env python
"""CRITIC PACKETS — anonymous passages for a separate critique agent (docs/CRITIC.md).

    python agent_mapper/critic.py OUT spec [spec ...]       spec = kind:id:diff:bars[:title words]
        kind = session (outputs/sessions/<id>, or <id>@112 for the map after step 112) or human (data/topmaps/<id>_*)
    python agent_mapper/critic.py pair OUT ID@112 ID 33-41 [--flip OTHER]
        two versions of one session as a blind pair: A and B in random order, the whole-song pace sheet of each, and
        ASK.md, the question to hand to the judge. --flip OTHER makes the second judge's copy, with the slots of the
        pair in folder OTHER swapped.

    python agent_mapper/critic.py whole OUT ID
        one whole map for one reader who looks for its weak places: every bar as text, the pace sheet, the arm paths in
        16-bar sheets and ASK.md. Best on a finished draft, before any blind pair (docs/CRITIC.md).

Writes OUT/<letter>.txt (song rows + notes, wrist rolls) and OUT/<letter>.png (arm path), in shuffled order, with no
names, sources or reasons in them. The key goes to OUT.key.json beside the folder: never show it to the critic.
"""
from __future__ import annotations

import json
import pathlib
import random
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import armpath as AP  # noqa: E402
import session as SE  # noqa: E402
import study as ST  # noqa: E402


def packet(kind: str, sid: str, diff: str, bars: str):
    s = ST.Study(sid, diff) if kind == "human" else SE.Session(sid)
    b0, b1 = s.bar_range(bars)
    sw = s.swings()
    # the same grid for all: a session made before the timing fix is read on its own grid
    view = SE.view(s, bars)
    view = "\n".join(re.sub(r"~(?=\s|$)", "", ln) if ln.startswith(("L map", "R map")) else ln for ln in view.splitlines())
    if kind == "human":            # a blind pair is about the cuts; walls would tell the judge which side is human
        view = "\n".join(ln for ln in view.splitlines() if not ln.startswith(("walls", "bombs")))
    roll = re.sub(r"\+0\.\d+", "", AP.text(sw, s.off, s.addr, b0, b1))
    return view + "\n\nWRIST ROLLS\n" + roll, (sw, s.off, b0, b1)


ASK = """# Judge one blind pair
Two versions, A and B, of bars {bars} of the same {diff} Beat Saber map for the same song. The letters carry no meaning.
Open only the files in this folder. Do not look for a key, and do not change any file.

How to read `A.txt` and `B.txt`: each bar has 16 columns (16ths). The instrument rows show what sounds. The `L map` and
`R map` rows show the cuts: column 0-3, row 0 (bottom) to 2 (top), arrow, then F or B for forehand or backhand; `(` and `)`
start and end an arc; `•` is a dot, cut in whatever direction the arm is going; `²` is one swing through a stack of blocks. Addresses are bar.beat.sub, sub 0-3. The PNGs show each arm's path; a thick arrow is a stack.
The rows come from a transcriber: melody times can be a 16th off. A map may follow the beat, or only the tune with its
gaps, or both; each is a legitimate choice, so judge how well it is carried out for someone who knows the song by ear.

1. **The passage.** Imagine playing both to the music, as someone who plays {diff} well. Which is more enjoyable, which
   expresses the music better, which is more comfortable? Choose one, and say how large the difference is: negligible,
   slight, clear or large. Name the two or three moments that decided it.
2. **The song.** Only then read `pace_A.txt` and `pace_B.txt`: the whole map, one line per bar. Which version serves the
   whole song better, and how large is that difference? Does it change your choice?
3. The worst moment in each version, with its address, and what you would do there instead.

Be blunt. Under 350 words.
"""


ASK_MAPS = """# Judge one blind pair
Two maps, A and B, of bars {bars} of the same song, {diff}. The letters carry no meaning.
""" + ASK.split("same song. The letters carry no meaning.\n")[1].split("2. **The song.**")[0] + """2. More notes is not better and fewer is not better. Say whether density influenced your choice.
3. The worst moment in each version, with its address, and what you would do there instead.

Be blunt. Under 300 words.
"""


def counts(view: str) -> dict:
    """Cuts and doubles in a packet's map rows, so nobody counts them by eye."""
    rows = [[bool(re.match(r"\d\d\S", w)) for w in re.sub(r"^[LR] map", "", ln).split()] for ln in view.splitlines() if ln.startswith(("L map", "R map"))]
    return {"cuts": sum(map(sum, rows)), "doubles": sum(a and b for l, r in zip(rows[::2], rows[1::2]) for a, b in zip(l, r))}


def pin(sid: str) -> str:
    """`ID` as `ID@N`, its present step: a key that names the live session says something else after the next edit."""
    h = pathlib.Path(__file__).resolve().parents[1] / "outputs" / "sessions" / sid / "history.jsonl"
    if "@" in sid or not h.exists():
        return sid
    return f"{sid}@{json.loads(h.read_text().splitlines()[-1])['n']}"


def pair(argv: list[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="critic.py pair")
    ap.add_argument("out")
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("bars")
    ap.add_argument("--flip", help="folder of the pair whose slots to swap")
    a = ap.parse_args(argv)
    a.old, a.new = pin(a.old), pin(a.new)
    import pace as PC
    out = pathlib.Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already holds something; choose a new folder")
    out.mkdir(parents=True, exist_ok=True)
    order = [a.old, a.new]
    if a.flip:
        was = json.loads(pathlib.Path(a.flip.rstrip("/") + ".key.json").read_text())
        if a.old not in (was["A"], was["B"]):
            raise SystemExit(f"{a.flip} is a pair of {was['A']} and {was['B']}: {a.old} is not in it")
        order = [a.new, a.old] if was["A"] == a.old else [a.old, a.new]
    else:
        random.SystemRandom().shuffle(order)
    diff = SE.Session(a.new).meta["difficulty"]
    n = {}
    for L, sid in zip("AB", order):
        s = SE.Session(sid)
        txt, d = packet("session", sid, diff, a.bars)
        n[L] = counts(txt)
        (out / f"{L}.txt").write_text(f"VERSION {L} · {diff}\n\n{txt}\n")
        AP.draw(*d, out / f"{L}.png", f"version {L}")
        (out / f"pace_{L}.txt").write_text(PC.report(s) + "\n")
    if (out / "A.txt").read_text().replace("VERSION A", "") == (out / "B.txt").read_text().replace("VERSION B", ""):
        print(f"⚠ the two versions are identical in bars {a.bars}")
    (out / "ASK.md").write_text(ASK.format(bars=a.bars, diff=diff))
    pathlib.Path(str(out).rstrip("/") + ".key.json").write_text(json.dumps({**dict(zip("AB", order)), "counts": n}, indent=1))
    print(f"pair in {out}: give the judge {out}/ASK.md. The key is {out}.key.json; read it after the verdict.")
    return 0


ASK_WHOLE = """# One whole {diff} map: where is it weak?

You are an experienced Beat Saber player and map critic, known for being hard to please. Judge this as a {diff} map for a {diff} player.
Use only the files in this folder. Change nothing.

- `map.txt`: every bar, {bars}. Each bar has 16 columns (16ths). The instrument rows show what sounds and how loud. The `L map` and `R map`
  rows show the cuts: column 0-3, row 0 (bottom) to 2 (top), arrow, then F or B for forehand or backhand; `(` and `)` start and end an arc;
  `²` is one swing through a stack of blocks. Addresses are bar.beat.sub, sub 0-3.
- `hear.txt`: read this first. Who leads and what drives in every section, and which sounds the cuts play. Ask of each section: does the player get to play the lead, does the map grow and breathe where the song does?
- `pace.txt`: the whole song on one page.
- `motion_*.png`: each arm's path, one still per half beat. Open every one of them.

Read all of `map.txt`, bar by bar, against the instruments, and look at every picture. Then answer bluntly, under 350 words:
1. The three best moments, and why.
2. The five weakest passages: exact bars, what is wrong for the player's arms or against the music, and one repair each with addresses, cells
   and cuts. Forehand and backhand must keep alternating in each hand. Say which bars are copies and whether the copy is earned.
3. Anything awkward or unfair for this level, with addresses.
4. One sentence: which single change would lift the map most?
"""


def whole(argv: list[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="critic.py whole")
    ap.add_argument("out")
    ap.add_argument("id")
    a = ap.parse_args(argv)
    import shutil

    import pace as PC
    import preview
    out = pathlib.Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already holds something; choose a new folder")
    out.mkdir(parents=True, exist_ok=True)
    s = SE.Session(pin(a.id))
    diff, last = s.meta["difficulty"], max(int(s.addr(x["b"]).split(".")[0]) for x in s.swings())
    txt, _ = packet("session", s.id, diff, f"1-{last}")
    (out / "map.txt").write_text(f"ONE MAP · {diff}\n\n{txt}\n")
    (out / "pace.txt").write_text(PC.report(s) + "\n")
    try:                                        # who leads, and what each section's cuts really play
        import hear as HE
        (out / "hear.txt").write_text(HE.show_song(HE.listen(s.meta["audio"])) + "\n\n" + HE.report(s, None) + "\n")
    except Exception as e:                      # a song without separated tracks can still be read
        print(f"no hear.txt: {e}")
    for b in range(1, last + 1, 16):
        e = min(b + 15, last)
        shutil.copy(str(preview.sheet(s, *s.bar_range(f"{b}-{e}"), 230, motion=True)).split("  (")[0], out / f"motion_{b:03d}-{e:03d}.png")
    (out / "ASK.md").write_text(ASK_WHOLE.format(diff=diff, bars=f"1-{last}"))
    print(f"whole map in {out}: give one fresh reader {out}/ASK.md. Take the holes, tangles and wrist rolls; test every change of an idea as a pair")
    return 0


def main(argv: list[str]) -> int:
    if argv and argv[0] == "whole":
        return whole(argv[1:])
    if argv and argv[0] == "pair":
        return pair(argv[1:])
    if not argv or argv[0].startswith("-"):
        print(__doc__)
        return 0
    out = pathlib.Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    specs = argv[1:]
    random.SystemRandom().shuffle(specs)  # never seed this from the packet: equal-shaped packets then all get one order
    key, n = {}, {}
    for i, sp in enumerate(specs):
        kind, sid, diff, bars = sp.split(":")[:4]
        L = chr(65 + i)
        txt, d = packet(kind, sid, diff, bars)
        (out / f"{L}.txt").write_text(f"PASSAGE {L} · difficulty {diff}\n\n{txt}\n")
        AP.draw(*d, out / f"{L}.png", f"passage {L}")
        key[L], n[L] = sp, counts(txt)
    if len(key) == 2 and specs[0].split(":")[3] == specs[1].split(":")[3]:
        (out / "ASK.md").write_text(ASK_MAPS.format(bars=bars, diff=diff))
        c = sorted(x["cuts"] for x in n.values())
        if c[1] > 1.2 * max(c[0], 1):
            print(f"⚠ {c[1]} cuts against {c[0]}: judges lean to the busier passage, so a win of the busier one proves less")
    pathlib.Path(str(out).rstrip("/") + ".key.json").write_text(json.dumps({**key, "counts": n}, indent=1))
    print(f"{len(key)} passages in {out}; key in {out}.key.json")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
