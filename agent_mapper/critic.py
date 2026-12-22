#!/usr/bin/env python
"""CRITIC PACKETS — anonymous passages for a separate critique agent (docs/CRITIC.md).

    python agent_mapper/critic.py OUT spec [spec ...]       spec = kind:id:diff:bars[:title words]
        kind = session (outputs/sessions/<id>) or human (data/topmaps/<id>_*)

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
    sw = s.swings() if kind == "human" else AP.swings(s.zip, diff)
    # the same grid for all: a session made before the timing fix is read on its own grid
    view = SE.view(s, bars)
    view = "\n".join(re.sub(r"~(?=\s|$)", "", ln) if ln.startswith(("L map", "R map")) else ln for ln in view.splitlines())
    roll = re.sub(r"\+0\.\d+", "", AP.text(sw, s.off, s.addr, b0, b1))
    return view + "\n\nWRIST ROLLS\n" + roll, (sw, s.off, b0, b1)


def main(argv: list[str]) -> int:
    if not argv or argv[0].startswith("-"):
        print(__doc__)
        return 0
    out = pathlib.Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    specs = argv[1:]
    random.SystemRandom().shuffle(specs)  # never seed this from the packet: equal-shaped packets then all get one order
    key = {}
    for i, sp in enumerate(specs):
        kind, sid, diff, bars = sp.split(":")[:4]
        L = chr(65 + i)
        txt, d = packet(kind, sid, diff, bars)
        (out / f"{L}.txt").write_text(f"PASSAGE {L} · difficulty {diff}\n\n{txt}\n")
        AP.draw(*d, out / f"{L}.png", f"passage {L}")
        key[L] = sp
    pathlib.Path(str(out).rstrip("/") + ".key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(key)} passages in {out}; key in {out}.key.json")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
