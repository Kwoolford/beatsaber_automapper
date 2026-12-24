#!/usr/bin/env python3
"""One command for a blind duel with films: old against new, seen through two simulated players.

    duel.py NAME ID@OLDSTEP ID BARS        # -> outputs/critic/NAME (ASK.md, texts, arm paths, pace sheets, four films)

Builds the blind pair (`critic.py pair`), has both players play both versions at the same time (`playthrough.py`), films the
bars, and adds the films under the pair's blind letters. A version's play is kept in outputs/play/duel by its content, so a
second duel on the same map costs nothing. Hand a fresh judge only the folder; NAME.key.json is for after the verdict.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO / "src")]
import session as SE  # noqa: E402

ROBO = pathlib.Path(os.environ.get("ROBO_SABER", REPO.resolve().parent / "third_party" / "robo-saber"))
FEEL = """
**Films.** `film_*_player1/2` show two simulated players playing each version: the body, not a score. A stumble is a hint, not a verdict.
Judge by feel first: play each bar in your head and say what your arms do, where it is powerful, where it bores or tires, and whether you can name what each arm is for.
"""


FAULTS = ("parity break (", "note inside a wall (", "two notes in one cell (", "sabers in each other's way (")


def digest(z: pathlib.Path) -> str:
    with zipfile.ZipFile(z) as f:
        return hashlib.sha1(b"".join(f.read(n) for n in sorted(f.namelist()) if n.endswith(".dat"))).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("name", "old", "new", "bars"):
        ap.add_argument(a)
    ap.add_argument("--flip", metavar="NAME", help="an earlier duel on the same old version: give the letters the other way round")
    a = ap.parse_args()
    import critic
    a.old, a.new = critic.pin(a.old), critic.pin(a.new)
    out = REPO / "outputs" / "critic" / a.name
    if out.exists():
        raise SystemExit(f"{out} is there already: choose another name")
    subprocess.run([sys.executable, str(HERE / "critic.py"), "pair", str(out), a.old, a.new, a.bars,
                    *(["--flip", str(out.with_name(a.flip))] if a.flip else [])], check=True, stdout=subprocess.DEVNULL)
    key = json.loads(out.with_name(a.name + ".key.json").read_text())
    py = str(ROBO / ".venv" / "bin" / "python")
    b0, b1 = (int(x) for x in (a.bars.split("-") * 2)[:2])
    side = {x: SE.Session(key[x]) for x in "AB"}      # kept: a past step's map file goes away with its session
    parts = [(x, min(x + 15, b1)) for x in range(b0, b1 + 1, 16)]       # a film longer than 16 bars is unreadable: split it
    jobs, locks, where = [], [], {x: REPO / "outputs" / "play" / "duel" / digest(side[x].zip) for x in "AB"}
    for d in sorted(set(where.values())):            # two duels on one map at once: the second waits, then reuses the first one's plays
        d.mkdir(parents=True, exist_ok=True)
        locks.append(open(d / "lock", "w"))
        fcntl.flock(locks[-1], fcntl.LOCK_EX)
    n = str(max(1, (os.cpu_count() or 4) // 10))        # four players at once: without a cap each takes every core and all of them crawl
    env = {**os.environ, "OMP_NUM_THREADS": n, "MKL_NUM_THREADS": n}
    for letter in "AB":
        s, d = side[letter], where[letter]
        z = d / "map.zip"
        shutil.copy(s.zip, z)
        for p in (0, 1):
            npz = d / f"p{p}.npz"
            film = " && ".join(f'"{py}" "{HERE / "playthrough.py"}" film "{npz}" {x}-{y} --bpm {s.meta["bpm"]} --phase={s.meta["phase"]}' for x, y in parts)
            play = f'"{py}" "{HERE / "playthrough.py"}" play "{z}" {s.meta["difficulty"]} --out "{d}" --player {p}'
            cmd = film if npz.exists() else f"{play} && {film}"
            jobs.append((letter, p, d, subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)))
    for letter, p, d, j in jobs:
        log = j.communicate()[0]
        for x, y in parts:
            img = d / f"p{p}_{x:03d}-{y:03d}.png"
            if j.returncode or not img.exists():
                raise SystemExit(f"version {letter}, player {p + 1} failed:\n{log[-1500:]}")
            shutil.copy(img, out / f"film_{letter}_player{p + 1}{f'_{x:03d}-{y:03d}' if len(parts) > 1 else ''}.png")
        said = [ln.split("; ")[-1] for ln in log.splitlines() if ln.startswith(("played", "stumbles"))]
        print(f"{'old' if key[letter] == a.old else 'new'} · player {p + 1}: " + " · ".join(said))
    with open(out / "ASK.md", "a") as f:
        f.write(FEEL)
    print("cuts, doubles: " + ", ".join(f"{'old' if key[x] == a.old else 'new'} {key['counts'][x]['cuts']}, {key['counts'][x]['doubles']}" for x in "AB"))
    for x in "AB":                                    # a fault in the notes wastes the judge: say it here, once more
        said = subprocess.run([sys.executable, str(HERE / "session.py"), key[x], "check"], capture_output=True, text=True).stdout
        for ln in said.splitlines():
            if ln.startswith(FAULTS):
                print(f"⚠ {'old' if key[x] == a.old else 'new'} · {ln[:150]}")
    print(f"packet: {out} (judge reads ASK.md; the key stays outside the folder)")
    for f in locks:                                     # the swapped copy needs the same plays
        f.close()
    if not a.flip:                                      # two near-equal maps, letters swapped: both readers chose B (2026-12-24)
        r = subprocess.run([sys.executable, __file__, a.name + "_swap", a.old, a.new, a.bars, "--flip", a.name], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"the swapped copy failed:\n{(r.stdout + r.stderr)[-800:]}")
        print(f"swapped copy: {out}_swap. Give each to its own judge; only a version both choose has won, and a lone 'slight' says nothing")


if __name__ == "__main__":
    main()
