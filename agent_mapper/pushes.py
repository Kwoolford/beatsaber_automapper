#!/usr/bin/env python
"""PUSHES — melody notes that arrive a 16th before a beat and ring over it.

    python agent_mapper/session.py <id> pushes [BARS]

A singer or a riff that lands early and holds can be the most recognisable rhythm in a phrase. In songs built on it (1f913, 2f365) the human
map often cuts the early note; in most others almost never (docs/MAPPING_RULES.md M35). On the bar score it is easy to read past: the attack sits in the last
column of a bar and the next bar opens with "~".

For every beat: the stems within 20 dB of the bar's loudest melody stem that attack one 16th before it, ring past it, and do not attack on
it. Two such stems make a push, three a strong one (*). Humans cut 62 % of these in 1f913 and 42 % in 2f365 (starred: 62 %), and next to none
in songs that do not lean on them. The view says what the map does there.

One stem is enough when it LEADS the bar (within 1 dB of the loudest melody stem); such lines say "lead". Measured on 14 human maps: the early
note is cut 69 % of the time in 271dc (any 16th before a beat there: 30 %), 51 % in 39624 (10 %), 67 % in 291b9 (52 %), 34 % in 2f365 (13 %),
and never in 1f767, 1f8d6 or 29bdb. So it belongs to the song: sing the hook, and if the word lands early, cut it early and let the beat rest.
"""
from __future__ import annotations

import songscore as SS

STEMS = ("vocals", "e_guitar", "ac_guitar", "piano", "keys", "wind", "strings")
NEAR = .04


def find(sc: dict, b0: int, b1: int) -> list[tuple[int, int, list[str]]]:
    """(bar, beat 0-3 of the beat it anticipates, stems; a single stem is there because it leads the bar)"""
    g = sc["grid"]
    st16 = g["spb"] / 4
    out = []
    loud = {k: sc["heard"].get(k) or [-99.0] * g["n_bars"] for k in STEMS}
    for bar in range(b0, b1 + 1):
        for beat in range(4):
            t = SS.bar_start(sc, bar) + beat * g["spb"]
            i = max(bar - (beat == 0), 1) - 1
            if i >= g["n_bars"]:
                continue
            top = max(v[i] for v in loud.values() if i < len(v))
            who, lead = [], False
            for k in STEMS:
                ns = sc["stems"].get(k, {}).get("notes") or []
                if i >= len(loud[k]) or loud[k][i] < top - 20:
                    continue
                early = [n for n in ns if abs(n[0] - (t - st16)) < NEAR and n[0] + n[1] > t + .4 * st16]
                if early and not any(abs(n[0] - t) < NEAR for n in ns):
                    who.append(SS.SHORT[k])
                    lead |= loud[k][i] >= top - 1
            if len(who) >= 2 or lead:
                out.append((bar, beat, who))
    return out


def text(s, bars: str | None = None) -> str:
    sc = s.score
    a, z = s.bar_range(bars) if bars else (1, sc["grid"]["n_bars"] - 1)
    at: dict = {}
    for n in s.map().notes:
        at.setdefault(round((n["b"] - s.off) * 4), set()).add("LR"[n["c"]])
    out, miss = [], 0
    for bar, beat, who in find(sc, a, z):
        q = ((bar - 1) * 4 + beat) * 4
        e, o = at.get(q - 1, set()), at.get(q, set())
        miss += not e
        out.append(f"{s.addr((q - 1) / 4 + s.off):8s} {('* ' if len(who) > 2 else '  ') + ('lead ' if len(who) == 1 else '') + '+'.join(who):30s} "
                   f"{'cut by ' + '+'.join(sorted(e)) if e else 'NOT CUT':12s} then beat: {'+'.join(sorted(o)) or 'empty'}")
    return "\n".join([f"# {len(out)} pushes, {miss} not cut (a question, not a fault: is the push what you would sing?)"] + out)
