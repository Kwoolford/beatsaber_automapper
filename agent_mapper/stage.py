#!/usr/bin/env python
"""THE STAGE — colours, environment and a light show for a map session (docs/TOOLKIT_PLAN.md v0.3).

A light show here is driven by the SONG SCORE (`songscore.py`), not by a guess from loudness: the kick,
snare, hat and crash hits of the drum stem, the vocal notes, the sfx hits, the sections and which ones
repeat, and the energy per bar. A preset is a starting point the agent runs with: after `stage`, every
event is an ordinary v3 light event that the session's light ops (`light`, `boost`, `lights clear`) can
change, and nothing stops the agent writing a show by hand.

    session.py <id> stage --palette synthwave --lights club --env BigMirrorEnvironment
    session.py <id> stage --colors left=#ff2a6d right=#05d9e8 walls=#d1f7ff   (custom, on top of a palette)
    session.py <id> stage --list                       # palettes, light presets, environments

Light presets
    calm         sustained colour per section, fades on bar downbeats, slow lasers; no flashes
    club         kick = back lasers, snare = ring lights, hats = side lasers (speed follows energy),
                 crash = ring spin + flash, boost colours in the high-energy sections
    concert      the centre light follows the vocals (colour by pitch: high = right colour), drums on
                 lasers at half density, ring zoom on section changes, a big flash at every drop
    strobe-free  club's timing with on/fade only (no flash) and at most one change per group per 8th:
                 for players who are sensitive to flashing light

Colours go to both places games read them: the v2.1 Info.dat colour scheme (base game) and SongCore's
per-difficulty `_customData` (custom-song mod). Environments listed are the ones driven by the classic
light events these presets write (types 0-4 lights, 8/9 rings, 12/13 laser speed).
"""

from __future__ import annotations

import json

PALETTES = {
    # name: left, right, env left, env right, walls, (boost left, boost right)
    "classic":   ("#c81414", "#288ed2", "#c81414", "#288ed2", "#ff3030", "#ff1f8f", "#00c8ff"),
    "synthwave": ("#ff2a6d", "#05d9e8", "#d300c5", "#01c5c4", "#f9c80e", "#ff6ec7", "#7df9ff"),
    "ember":     ("#ff5a1f", "#ffd23f", "#ff3d00", "#ffa000", "#8b1e00", "#ff7b00", "#fff07c"),
    "rock":      ("#ff2a2a", "#1fb6ff", "#ff5a1f", "#8a2be2", "#ff3d00", "#ff1744", "#00e5ff"),
    "ice":       ("#e0f7ff", "#2f6bff", "#9bdcff", "#3a5bff", "#c4e9ff", "#ffffff", "#6c8cff"),
    "toxic":     ("#9dff00", "#ff00b3", "#6aff00", "#e600ff", "#00ffa8", "#d4ff4f", "#ff5ee6"),
    "mono":      ("#f2f2f2", "#7a7a7a", "#ffffff", "#9a9a9a", "#bdbdbd", "#ffffff", "#cfcfcf"),
}
PRESETS = ("calm", "club", "concert", "strobe-free")
ENVIRONMENTS = ("DefaultEnvironment", "TriangleEnvironment", "NiceEnvironment", "BigMirrorEnvironment",
                "KDAEnvironment", "MonstercatEnvironment", "CrabRaveEnvironment", "DragonsEnvironment",
                "OriginsEnvironment", "PanicEnvironment", "RocketEnvironment", "GreenDayEnvironment",
                "TimbalandEnvironment", "FitBeatEnvironment", "LinkinParkEnvironment", "BTSEnvironment",
                "KaleidoscopeEnvironment", "InterscopeEnvironment", "SkrillexEnvironment", "BillieEnvironment",
                "HalloweenEnvironment", "GagaEnvironment")

# v3 basic event types and values
BACK, RING, LEFT, RIGHT, CENTER, SPIN, ZOOM, LSPEED, RSPEED = 0, 1, 2, 3, 4, 8, 9, 12, 13
OFF = 0
ON, FLASH, FADE = {"R": 1, "L": 5}, {"R": 2, "L": 6}, {"R": 3, "L": 7}   # R = right (blue) env colour
GROUP_NAMES = {"back": BACK, "ring": RING, "left": LEFT, "right": RIGHT, "center": CENTER,
               "spin": SPIN, "zoom": ZOOM, "lspeed": LSPEED, "rspeed": RSPEED}


def _rgb(h: str) -> dict:
    h = h.lstrip("#")
    return {"r": round(int(h[0:2], 16) / 255, 4), "g": round(int(h[2:4], 16) / 255, 4),
            "b": round(int(h[4:6], 16) / 255, 4)}


def palette(name: str, custom: dict | None = None) -> dict:
    if name not in PALETTES:
        raise ValueError(f"palette must be one of {', '.join(PALETTES)}")
    keys = ("left", "right", "env_left", "env_right", "walls", "boost_left", "boost_right")
    p = dict(zip(keys, PALETTES[name]))
    for k, v in (custom or {}).items():
        if k not in keys:
            raise ValueError(f"colour key must be one of {', '.join(keys)}")
        p[k] = v if v.startswith("#") else "#" + v
    p["name"] = name if not custom else f"{name}+custom"
    return p


def apply_info(info: dict, diff: str, pal: dict | None, env: str | None) -> dict:
    """Write palette and environment into an Info.dat (v2.1) dict, in place."""
    if env:
        if env not in ENVIRONMENTS:
            raise ValueError(f"environment must be one of {', '.join(ENVIRONMENTS)}")
        info["_environmentName"] = env
    if pal:
        a = lambda h: {**_rgb(h), "a": 1.0}  # noqa: E731
        info["_colorSchemes"] = [{"useOverride": True, "colorScheme": {
            "colorSchemeId": f"toolkit-{pal['name']}",
            "saberAColor": a(pal["left"]), "saberBColor": a(pal["right"]),
            "environmentColor0": a(pal["env_left"]), "environmentColor1": a(pal["env_right"]),
            "obstaclesColor": a(pal["walls"]),
            "environmentColor0Boost": a(pal["boost_left"]), "environmentColor1Boost": a(pal["boost_right"])}}]
        for st in info.get("_difficultyBeatmapSets", []):
            for bm in st["_difficultyBeatmaps"]:
                if bm["_difficulty"] != diff:
                    continue
                bm["_beatmapColorSchemeIdx"] = 0
                cd = bm.setdefault("_customData", {})
                cd.update({"_colorLeft": _rgb(pal["left"]), "_colorRight": _rgb(pal["right"]),
                           "_envColorLeft": _rgb(pal["env_left"]), "_envColorRight": _rgb(pal["env_right"]),
                           "_envColorLeftBoost": _rgb(pal["boost_left"]),
                           "_envColorRightBoost": _rgb(pal["boost_right"]),
                           "_obstacleColor": _rgb(pal["walls"])})
    return info


# ───────────────────────────────────────────────────────────── light shows
def _ev(b: float, et: int, i: int, f: float = 1.0) -> dict:
    return {"b": round(b, 4), "et": et, "i": i, "f": round(f, 3)}


def show(sc: dict, preset: str, spb: float) -> tuple[list[dict], list[dict]]:
    """(basicBeatmapEvents, colorBoostBeatmapEvents) for a song score and preset."""
    if preset not in PRESETS:
        raise ValueError(f"light preset must be one of {', '.join(PRESETS)}")
    g = sc["grid"]
    B = lambda t: t / spb                                     # noqa: E731  seconds -> map beat
    bar_b = lambda bar: (g["phase"] + (bar - 1) * g["bar_s"]) / spb   # noqa: E731
    energy = sc["energy"]
    hits = [h for h in sc["stems"]["drums"]["hits"] if h[-1] >= -20]
    by = {p: [h for h in hits if h[1] == p] for p in ("kick", "snare", "hat", "crash")}
    vox = [n for n in sc["stems"]["vocals"]["notes"] if n[4] >= -20]
    ev, boost = [], []
    secs = sc["sections"]
    soft = preset in ("calm", "strobe-free")
    flash = FADE if soft else FLASH

    def E(t):                                                 # energy of the bar holding time t
        bar = int((t - g["phase"]) // g["bar_s"]) + 1
        return energy[min(max(bar, 1), len(energy)) - 1]

    # section colour: alternate L/R per section, first appearance vs repeat gets the other colour
    side = {}
    for k, s in enumerate(secs):
        side[s["bar0"]] = "L" if k % 2 == 0 else "R"
    for k, s in enumerate(secs):
        b0 = bar_b(s["bar0"])
        c = side[s["bar0"]]
        e = sum(energy[s["bar0"] - 1:s["bar0"] - 1 + s["bars"]]) / max(s["bars"], 1)
        ev.append(_ev(b0, CENTER, ON[c], 0.6 + 0.04 * e))
        ev.append(_ev(b0, ZOOM, 0))
        if preset == "concert" and k and e >= 7:
            for grp in (BACK, RING, LEFT, RIGHT):
                ev.append(_ev(b0, grp, FLASH[c], 1.2))
        if preset in ("club", "concert"):
            boost.append({"b": round(b0, 4), "o": e >= 8})
        if preset == "calm":
            for bar in range(s["bar0"], s["bar0"] + s["bars"]):
                ev.append(_ev(bar_b(bar), RING, FADE[c], 0.4 + 0.05 * energy[bar - 1]))
                ev.append(_ev(bar_b(bar), BACK, ON[c], 0.3 + 0.04 * energy[bar - 1]))
                ev.append(_ev(bar_b(bar), LSPEED, 1))
                ev.append(_ev(bar_b(bar), RSPEED, 1))
            continue
    if preset == "calm":
        return sorted(ev, key=lambda e: e["b"]), boost

    stride = 2 if preset == "concert" else 1
    last: dict[int, float] = {}

    def put(t, grp, i, f=1.0):
        b = B(t)
        if preset == "strobe-free" and b - last.get(grp, -9) < 0.5 - 1e-3:
            return
        last[grp] = b
        ev.append(_ev(b, grp, i, f))

    def col(t):
        bar = int((t - g["phase"]) // g["bar_s"]) + 1
        s = next((x for x in reversed(secs) if x["bar0"] <= bar), secs[0])
        return side[s["bar0"]]

    for j, h in enumerate(by["kick"][::stride]):
        put(h[0], BACK, flash[col(h[0])], min(1.2, 0.5 + 0.6 * h[2]))
    for j, h in enumerate(by["snare"][::stride]):
        c = "R" if col(h[0]) == "L" else "L"
        put(h[0], RING, flash[c], min(1.2, 0.5 + 0.6 * h[2]))
    for j, h in enumerate(by["hat"][::stride * 2]):
        grp = LEFT if j % 2 == 0 else RIGHT
        put(h[0], grp, (FADE if soft else FLASH)[col(h[0])], 0.8)
        ev.append(_ev(B(h[0]), LSPEED if grp == LEFT else RSPEED, max(1, E(h[0]) - 1)))
    for h in by["crash"]:
        if E(h[0]) >= 6:
            ev.append(_ev(B(h[0]), SPIN, 0))
            if not soft:
                put(h[0], CENTER, FLASH[col(h[0])], 1.2)
    if preset == "concert":
        for n in vox:
            c = "R" if n[2] >= 67 else "L"
            ev.append(_ev(B(n[0]), CENTER, ON[c], 0.5 + 0.5 * min(n[3], 1)))
            ev.append(_ev(B(n[0] + n[1]), CENTER, FADE[c], 0.6))
    for h in sc["stems"]["sfx"]["hits"]:
        if h[-1] >= -15 and h[1] >= 0.5:
            ev.append(_ev(B(h[0]), ZOOM, 0))
    # lights out where the song is silent (energy 0 bars)
    for bar, e in enumerate(energy, 1):
        if e == 0:
            for grp in (BACK, RING, LEFT, RIGHT, CENTER):
                ev.append(_ev(bar_b(bar), grp, OFF, 0))
    return sorted(ev, key=lambda e: (e["b"], e["et"])), boost


def listing() -> str:
    out = ["palettes (left right env-left env-right walls boost-left boost-right):"]
    out += [f"  {k:10s} " + " ".join(v) for k, v in PALETTES.items()]
    out.append("light presets: " + ", ".join(PRESETS))
    out.append("environments (classic light events): " + ", ".join(ENVIRONMENTS))
    out.append("light ops (session do): light A GROUP VALUE [brightness] · boost A on|off · lights clear a-b\n"
               "  GROUP back ring left right center spin zoom lspeed rspeed · VALUE off | on/flash/fade + L|R "
               "(e.g. flashL, onR) | a number (speed groups)")
    return "\n".join(out)


def stats(dat: dict) -> str:
    ev = dat.get("basicBeatmapEvents", [])
    from collections import Counter
    inv = {v: k for k, v in GROUP_NAMES.items()}
    c = Counter(inv.get(e["et"], str(e["et"])) for e in ev)
    flashes = sum(1 for e in ev if e["et"] in (BACK, RING, LEFT, RIGHT, CENTER) and e["i"] in (2, 6))
    same = Counter((round(e["b"], 3), e["et"]) for e in ev)
    clash = sum(1 for n in same.values() if n > 1)          # the game shows only one of them
    return (f"{len(ev)} light events (" + ", ".join(f"{k} {v}" for k, v in c.most_common()) + f"), {flashes} flashes, "
            f"{len(dat.get('colorBoostBeatmapEvents', []))} boost switches"
            + (f", {clash} times where one group has two events at once" if clash else ""))


if __name__ == "__main__":
    print(listing())
    print(json.dumps(palette("synthwave"), indent=1))
