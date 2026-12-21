#!/usr/bin/env python
"""THE VERDICT — one page on a map, in Kyle's vocabulary, every red an address and a tool.

★**Why (TODO P4, 2026-09-02).** Three instruments now read a map and they disagree on
purpose: the **queries** (`scripts/queries.py`) measure *wrong* — his defect codes, each
hit a bar; the **tutor** (`scripts/tutor.py`) measures *like him* — did we answer the
song's situations the way the top human map of this song did; the **judge** (`mapjudge`)
measures *typical* — a corpus percentile that a bland map passes. `TUTOR__1f8d6` was
0 hits / 4 of 15 / PASS; the pulse build of the same song was 4 hits / 1 of 15 / a higher
p. Nobody should have to run three commands and hold the three frames in their head to
decide whether a map ships. This prints them on one page and says SHIP? — and the bench
line underneath is COMPUTED every time (`bench.run_score`), so a reader that drifts from
his verdicts announces it on every verdict it gives.

    verdict.py <map.zip>                  # song id from the file stem, --vs auto
    verdict.py <map.zip> --song 1f8d6 --no-bench --json out.json

Colours. **🔴** = a code whose hits cover ≥ 10 % of the bars (his "the VAST MAJORITY is A+"
was a map with FLOW on 2 %), or ANY hit of D1 / D3 / ELEMENTS (one missed drop is a
wrong drop). **🟡** = hits under 10 % — ship, but read them. **✅** = asked, nothing.
**⚪** = could not be asked (no human map of this song). SHIP? is NO on any red, and
every red line ends with the bars to open in the score and the tool that fixes them.

★**ABSENCE is on the page since 2026-09-10 (P5b)** and it is the one block that does not
ask "is what is HERE out of range". `audit_map.py` had counted these two gestures since
August and nothing that decides SHIP? ever read them, so two maps went to the compete test
on a page that said *nothing located* while one of them used zero doubles and neither ever
handed a passage to one hand. Absence does not raise a number; it has to be asked for.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import re
import sys
from collections import defaultdict

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[0]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


Q = _load("queries")
bench = _load("bench")
tutor = _load("tutor")

# What each code is called at the table, and what fixes it. The tool column is the
# point of the page: a red that names no tool is a complaint, not a task.
CODES = [
    ("EMPTY", "empty / not playing the song", "mapctl auto --bars a-b --target-notes N, or copy the tutor's rows (tutor.py --bars, mapedit.py from)"),
    ("D1", "very slow overall", "raise --nps / --target-notes per section; read q_events ratios"),
    ("D6", "nps wasted (doubles / over-dense)",
     "read the why: 'doubles' -> lower --doubles-rate; 'over-dense' -> the doubles rate does nothing "
     "(0/6 on the eval set): mapctl clear --bars a-b then auto with a smaller --target-notes, or "
     "rebuild at the tutor's density (--nps; cleared 1f9a0 3/3 but added D4, did not clear 1fbfb)"),
    ("FLOW", "does not flow (jitter off the grid)", "mapedit.py: move the odd-16th notes onto the 8th grid, or clear+auto without --pulse"),
    ("D2", "slightly off beat (shifted grid)", "mapedit.py shift --bars a-b, or re-init with --phase-shift; check ON/±ms in the score"),
    ("D4", "not following the main vocals", "mapctl auto --bars a-b --follow vocals; the why names the unanswered words"),
    ("D3", "drop at the wrong time", "mapedit.py: first note on the bar line, density step like the tutor's (tutor.py --bars)"),
    # ⚠️`mapctl walls --bars a-b` was named here until 2026-09-12 and has never existed.
    ("ELEMENTS", "walls / arcs / chains",
     "walls.py <zip> --out <zip> --song <sid> --per-map N (re-places all of them, song-driven "
     "corridors; needs an onset cache or it silently uses the legacy one-mode draw)"),
    ("BREATHING", "playing through the rest he leaves",
     "mapedit.py delete the notes in his rest (the score shows E and an empty KIT there); or mapctl clear --bars a-b"),
    ("SCATTER", "nothing comes back to lock into",
     "if its margin reads >= 0.7, rebuild with autobuild --palette 20 (three song sets: cleared 13 "
     "of 14 such, 10 of 10 at >= 0.8; 0.6-0.7 2 of 5; below 0.6 none; judge p -0.1 to -0.35); otherwise "
     "tutor.py <song> --bars a-b then mapedit.py from — copy the figure the human REPEATS"),
]
# ★BREATHING is ALWAYS_RED: a rest is a PLACE, not a share. The seven bars of 1f333 are 3 % of
# the map and no share threshold would ever have called them -- Kyle names them by ear.
# ★SCATTER is ALWAYS_RED for the mirror reason: it is one map-wide verdict, so its share of
# bars is always ~0 and no share threshold could ever reach it.
ALWAYS_RED = {"D1", "D3", "ELEMENTS", "BREATHING", "SCATTER"}
RED_SHARE = 0.10


def load_arrays(src: pathlib.Path, song: str | None, vs: str):
    """Arrays for a zip (built with the human reference) or a score.py --npz file."""
    if src.suffix == ".npz":
        z = np.load(src, allow_pickle=True)
        return {k: z[k] for k in z.files}, None, None
    from agent_mapper import score as S
    sid = song or next(iter(re.findall(r"[0-9a-f]{4,6}", src.stem)), None) or S._sid_from_info(src)
    m, song_obj, how, vsm, lat, sc, mc, hc = S.build(pathlib.Path(src), sid, 4, vs, False)
    arrs = S.to_arrays(m, sc, mc, lat, hc, vsm.difficulty if vsm is not None else "")
    header = S.header_lines(m, song_obj, sc, mc, lat, how, vsm)
    return arrs, dict(sid=sid, m=m, mc=mc, hc=hc, vs=vsm, header=header), song_obj


def collisions(m) -> list[tuple[float, int, int, str]]:
    """Every (beat, x, y, kind) where two objects share a cell at one instant.

    ★2026-09-17q: the PLAYABILITY line read `parity violations 0` on a 1f333 build with 26 of
    these (red and blue stacked in one cell) -- parity and resets cannot see them.
    kind: `two_colour` (red + blue in one cell: impossible) and `note_on_bomb` are RED;
    `dup_same` (one colour twice: cut as one) is a yellow; bomb on bomb is ignored.
    Control, 1109 unmodded human maps (2026-09-17s): two_colour 0 maps, note_on_bomb 1,
    dup_same 9 -- while every collision in the four best_2026-09-17 builds is two_colour.
    ⚠️Noodle / Mapping Extensions maps move objects off the grid and fire here; not our case.
    """
    cell: dict[tuple[int, int, int], list] = defaultdict(list)
    for n in m.notes:
        cell[(round(float(n.beat) * 48), int(n.x), int(n.y))].append(int(n.color))
    for b in m.bombs:
        cell[(round(float(b["b"]) * 48), int(b["x"]), int(b["y"]))].append(None)
    out = []
    for k, objs in sorted(cell.items()):
        if len(objs) < 2:
            continue
        cols = {c for c in objs if c is not None}
        kind = ("two_colour" if len(cols) > 1 else "note_on_bomb" if cols and None in objs
                else "dup_same" if cols else "")
        if kind:
            out.append((k[0] / 48, k[1], k[2], kind))
    return out


def _span(h: tuple) -> tuple[int, int]:
    b0 = int(h[2]); b1 = int(h[4]) if len(h) > 4 and h[4] else b0
    return b0, b1


def _spans_text(hits: list[tuple], limit: int = 4) -> str:
    spans = [_span(h) for h in hits]
    txt = ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in spans[:limit])
    if len(spans) > limit:
        txt += f" … ×{len(spans)}"
    return txt


def judge(src: pathlib.Path, sid: str | None) -> dict | None:
    """The typicality gate, as a caveat line: PASS/FAIL, p, and why."""
    try:
        from beatsaber_automapper.evaluation import mapjudge as mj
        sweep = _load("sweep_snap")
        on = sweep.onsets_for(sid) if sid else None
        res = mj.judge_zip(src, onsets=on, reference=mj.load_reference())
        return dict(verdict=res.verdict(), p=float(res.p_value), viol=int(res.viol or 0),
                    why=res.why_fail(), onset=float(res.align_value or 0),
                    deaf=on is None)
    except Exception as e:  # noqa: BLE001
        return dict(error=str(e))


def tutor_line(sid: str | None, arrs: dict) -> tuple[str, list[dict]]:
    """`N/M situations his way` and the ones that differ, with their bars."""
    if not sid or not Q.has_human(arrs):
        return "⚪ no tutor (no human map of this song)", []
    sits = tutor.find_situations(arrs)
    bar = arrs["bar"]; sub = int(arrs["sub"])
    diffs = []; same = 0
    for s in sits:
        t = tutor.pattern(arrs["human"], bar, s["bar"], sub)
        o = tutor.pattern(arrs["map"], bar, s["bar"], sub)
        if tutor.same_way(t, o):
            same += 1
        else:
            diffs.append(dict(bar=s["bar"], kind=s["kind"], song=s["song"],
                              tutor=tutor._fmt(t), ours=tutor._fmt(o)))
    word = f"{same}/{len(sits)} situations his way"
    return word, diffs


def _gestures(arr: np.ndarray) -> dict:
    """The two gestures `audit_map.py`'s ABSENCE block counts, from the lattice arrays.

    `doubles` = instants where both hands strike ÷ instants with any note. `lead_runs` =
    passages of ≥ 4 consecutive notes belonging to ONE hand (a double breaks a run: both
    hands are playing, so neither is leading).
    """
    import itertools
    L, R = Q.hands(arr)
    ev = L | R
    n_ev = int(ev.sum())
    seq = ["b" if (l and r) else ("L" if l else "R")
           for l, r in zip(L, R) if l or r]
    runs = sum(1 for k, g in itertools.groupby(seq) if k != "b" and len(list(g)) >= 4)
    return dict(doubles=(int((L & R).sum()) / n_ev if n_ev else 0.0), lead_runs=runs,
                events=n_ev)


# ★How close to a threshold still counts as "no margin". 2.0 flags a code passing at up to
# twice its red line; `1f8d6`'s 1-against-0.5 lands here (2026-09-13k).
MARGIN_FACTOR = 2.0
# ★And for a code whose threshold is a RATIO, "no margin" is being within this fraction of it.
# One rule for every such code: the first pass used 20 % for ELEMENTS and 20 % for SCATTER by
# eye and missed 1f913's echo gap at 0.118 against a 0.150 line by a thousandth.
NEAR_FRAC = 0.25


def absence_lines(arrs: dict) -> list[dict]:
    """ABSENCE — gestures the map never uses at all, on the gate (P5b DoD, 2026-09-10).

    ★**Why this is on the page.** `audit_map.py` has printed these two counts since
    2026-08-24 and **nothing that decides SHIP? ever read them**: `LOOP__1f333` and
    `NOPULSE__1f8d6` were staged for the compete test on a page that said *nothing located*
    while one of them uses zero doubles and neither hands a passage to one hand. Every query
    asks whether what is HERE is out of range, and `READING.md`'s rule is the opposite —
    *"absence does not raise a number."* A gesture used on zero instants cannot be out of
    range; it simply is not there.

    The reference is **this song's human map** where there is one (the project's rule: the
    corpus median is a floor, not the target) and the 250-map corpus percentiles otherwise.
    🔴 = the gesture is effectively unused while the human of this song uses it materially;
    🟡 = under the corpus 5th percentile. A red here is a red on the page: that is the whole
    point of wiring it in.
    """
    ours = _gestures(arrs["map"])
    his = _gestures(arrs["human"]) if Q.has_human(arrs) else None
    ref = {}
    p = REPO / "outputs" / "absence_reference.json"
    if p.exists():
        ref = json.loads(p.read_text())
    out = []
    for key, name, zero, corpus_key in (
            ("doubles", "doubles (both hands on one instant)", 0.005, "double_share"),
            ("lead_runs", "lead-hand passages (4+ notes, one hand)", 0.5, "lead_runs")):
        mine = ours[key]
        theirs = his[key] if his else None
        c = ref.get(corpus_key, {})
        fmt = (lambda v: f"{v:.1%}") if key == "doubles" else (lambda v: f"{v:g}")
        # "materially" = the human of this song is at least at the corpus 25th percentile,
        # so a ballad where he too uses almost none never turns this red.
        his_uses = theirs is not None and theirs >= c.get("p25", 0)
        state = "✅"
        if mine < zero and (his_uses if theirs is not None else bool(c)):
            state = "🔴"
        elif "p5" in c and mine < c["p5"]:
            state = "🟡"
        # ★★**A CODE PASSING AT ITS THRESHOLD IS NOT REALLY PASSING** (2026-09-13k). `1f8d6`
        # read `SHIP? YES` while sitting on exactly **1** lead-hand passage against a red at
        # "effectively zero", and on **0.50x** wall coverage against a red below 0.50x. A 7 %
        # change in wall length and one lost hand-run turned both red -- and an iteration went
        # into a wrong hypothesis ("an ordering problem") before anyone looked at the margin.
        # ⇒Say it on the page: a pass with no room is a different fact from a pass.
        near = state == "✅" and mine <= zero * MARGIN_FACTOR
        out.append(dict(key=key, name=name, state=state, ours=mine, human=theirs, near=near,
                        text=(f"{fmt(mine)}"
                              + (f"   human of this song {fmt(theirs)}" if theirs is not None else "")
                              + (f"   corpus median {fmt(c['median'])}" if "median" in c else "")
                              + ("   ⚠️NO MARGIN — one fewer and this is red" if near else ""))))
    return out


def verdict(src: pathlib.Path, song: str | None = None, vs: str = "auto",
            with_bench: bool = True) -> dict:
    arrs, built, song_obj = load_arrays(src, song, vs)
    sid = built["sid"] if built else song
    n_bars = int(np.asarray(arrs["bar"]).max())
    hits = Q.q_all(arrs)
    by: dict[str, list[tuple]] = defaultdict(list)
    for h in hits:
        by[h[0]].append(h)
    human = Q.has_human(arrs)
    lines: list[dict] = []
    reds = yellows = 0
    # ★Codes that compare our LEVEL to the reference's cannot be asked across two declared
    # difficulties (queries.cross_difficulty) -- they show ⚪, the same state as "no human map
    # of this song", because that is what they are: a reference that cannot answer this.
    cross = Q.cross_difficulty(arrs)
    LEVEL = {"EMPTY", "D1", "D4"}
    for code, name, tool in CODES:
        hs = by.get(code, [])
        askable = (human or code in ("FLOW", "D2")) and not (cross and code in LEVEL)
        if not askable:
            state = "⚪"
        elif not hs:
            state = "✅"
        else:
            share = bench.coverage(hs, {code}, n_bars)
            state = "🔴" if (code in ALWAYS_RED or share >= RED_SHARE) else "🟡"
        reds += state == "🔴"; yellows += state == "🟡"
        lines.append(dict(code=code, name=name, state=state, n=len(hs),
                          share=bench.coverage(hs, {code}, n_bars) if hs else 0.0,
                          spans=_spans_text(hs), first=(hs[0][3] if hs else ""),
                          tool=tool, hits=[dict(t=float(h[1]), bar=int(h[2]),
                                                end=int(h[4]) if len(h) > 4 else int(h[2]),
                                                why=h[3]) for h in hs]))
    play = None
    if built:
        mc = built["mc"]
        hc = built.get("hc")
        play = dict(violations=int(mc.violations), resets=int(mc.resets),
                    human_resets=(int(hc.resets) if hc is not None else None))
        # ★Resets are legal (a stop-and-reverse the player can make in time) but each is
        # a re-cock; the 1f767 loop thinned a section by deleting the alternating notes
        # and went 0 -> 27 while this line stayed green (his map: 4). Yellow past twice
        # his count + 2 (no human: past 12) — read `mapedit.py resets`, never ship blind.
        limit = 2 * play["human_resets"] + 2 if play["human_resets"] is not None else 12
        play["reset_warn"] = play["resets"] > limit
        m = built["m"]
        allc = collisions(m)
        play["collisions"] = [(b, x, y, int(b // 4) + 1) for b, x, y, k in allc if k != "dup_same"]
        play["duplicates"] = sum(1 for c in allc if c[3] == "dup_same")
        if play["violations"] or play["collisions"]:
            reds += 1
        elif play["reset_warn"] or play["duplicates"]:
            yellows += 1
    absence = absence_lines(arrs)
    # ★★**EVERY code reports its own margin** (2026-09-13q). This page recomputed two of
    # them beside `queries.py` for a day; both thresholds now live once, in the query that
    # owns them. Only codes that did NOT fire are shown a margin — for one that fired, the
    # bars in its `why` are the story. ⚠️The invariant, asserted on the songset: a reported
    # `room` is below 1.00 **iff** the code fired. A margin that disagrees with its own code
    # is worse than no margin.
    margins: dict[str, str] = {}
    # ★A FIRED code's margin, kept apart so `margins` keeps meaning "codes that passed". The fix
    # for SCATTER depends on it (2026-09-17c/k: `--palette 20` clears 11 of 11 reds whose room is
    # >= 0.7, 2 of 5 at 0.6-0.7, none below), so the page prints it on the red line.
    red_margins: dict[str, str] = {}
    try:
        _rep: dict = {}
        for _q in (Q.q_events, Q.q_flow, Q.q_vocals, Q.q_drops,
                   Q.q_elements, Q.q_breathing, Q.q_scatter):
            _q(arrs, report=_rep)
        for _code, (_txt, _room) in _rep.items():
            if _code in {h[0] for h in hits}:
                red_margins[_code] = f"{_txt}   (room {_room:.2f}; 1.00 is the line)"
                continue
            margins[_code] = _txt + ("   ⚠️NO MARGIN" if _room < 1 + NEAR_FRAC else "")
    except Exception:  # noqa: BLE001
        pass
    reds += sum(1 for a in absence if a["state"] == "🔴")
    yellows += sum(1 for a in absence if a["state"] == "🟡")
    unnamed = unnamed_line(src) if src.suffix == ".zip" else None
    if unnamed and unnamed["state"] == "🟡":
        yellows += 1
    tut_word, tut_diffs = tutor_line(sid, arrs)
    jd = judge(src, sid) if src.suffix == ".zip" else None
    # P0's gate stands: parity -> alignment floor -> requested density -> typicality.
    # A FAIL there is a red here; the page says which gate and never ranks by p.
    if jd and jd.get("verdict") not in (None, "PASS"):
        reds += 1
    bench_res = None
    if with_bench:
        bench_res = bench.run_score(Q.q_all, "queries:q_all", echo=lambda *a, **k: None)
    ship = "NO" if reds else "YES"
    return dict(map=str(src), song=sid, n_bars=n_bars, human=human, lines=lines, reds=reds,
                difficulty=str(arrs.get("difficulty", "")),
                human_difficulty=str(arrs.get("human_difficulty", "")),
                yellows=yellows, ship=ship, playability=play, absence=absence, unnamed=unnamed, margins=margins, red_margins=red_margins, tutor=tut_word,
                tutor_diffs=tut_diffs, judge=jd, header=(built["header"] if built else []),
                bench=(None if bench_res is None else
                       dict(line=bench_res["line"], bad=bench_res["bad"],
                            hits=bench_res["hits"], n_rows=bench_res["n_rows"])))


def unnamed_line(src: pathlib.Path) -> dict | None:
    """UNNAMED — where the map sits outside humans on something NO query names (2026-10-05).

    `scripts/outlier_sweep.py`: ~130 plain quantities vs the 400 human maps nearest in nps, and per
    8-bar window vs 19 414 human windows. Every flaw Kyle found on load was one nobody had named
    (colour stacks, 88 % both-down doubles, inward diagonals, centre vision blocks on 100 % of the
    09-17 autobuilds); on his labels it reads Hunger_AGENT (DEFECT) 22/23 windows vs Hunger_BEFORE
    (PREFERRED) 4. 🟡 only: a far tail is a place to READ, not a proven defect — no feature here has
    a human control showing it costs play. Thresholds are the held-out human p95s.
    """
    try:
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        import outlier_sweep as O
        from agent_mapper.score import load_map
        from agent_mapper.fingerprint import fingerprint
        names, X, ids = O.load_table()
        ctl = json.loads((O.TABLE.parent / "control.json").read_text())
        lctl = json.loads((O.TABLE.parent / "lcontrol.json").read_text())
        m = load_map(src)
        pl = O.place(fingerprint(m), names, X, ids, exclude=src.stem)
        fl = sorted(O.flags(pl), key=lambda r: r[2])
        n0 = sum(r[7] == 0 for r in pl)
        ln, lX, llnps, lids = O.lload()
        ws = O.windows(m)
        lw = [(b, O.lplace(f, ln, lX, llnps, lids, exclude=src.stem)) for b, f in ws]
        lw = [(b, h) for b, h in lw if h]
    except Exception as e:  # noqa: BLE001
        return dict(state="⚪", text=f"outlier sweep unavailable: {e!r}"[:120])
    over = (len(fl) > ctl["pct"]["95"] or len(lw) > lctl["flagged_windows_per_map"]["95"] or n0 > 2)
    worst = "; ".join(f"{nm} {v:.2f} (human p50 {p50:.2f}, {nmore}/{nref})"
                      for nm, v, rar, side, p5, p50, p95, nmore, nref in fl[:4])
    return dict(state="🟡" if over else "✅", n=len(fl), beyond_all=n0, windows=len(lw),
                n_windows=len(ws), worst=worst, window_bars=[b for b, _ in lw],
                text=(f"{len(fl)} map-wide far tails (human p95 {ctl['pct']['95']:.0f}), {n0} beyond EVERY "
                      f"human (p95 2); {len(lw)}/{len(ws)} 8-bar windows (human p95 "
                      f"{lctl['flagged_windows_per_map']['95']:.0f})"))


def render(v: dict) -> str:
    L = []
    src = pathlib.Path(v["map"]).name
    hdr = f"# VERDICT  {src}  —  song {v['song']} · {v['n_bars']} bars"
    if v["header"]:
        hdr += "  ·  " + v["header"][0].split("—", 1)[1].strip()
    L.append(hdr)
    if v["bench"]:
        b = v["bench"]
        L.append(f"# reader: {b['line']}  ({b['hits']} of {b['n_rows']} bench rows hit — "
                 f"computed now, never typed)")
        if b["bad"]:
            L.append("# 🔴 THE READER IS REFUTED ON HIS VERDICTS — fix queries.py before trusting this page")
    if not v["human"]:
        L.append("# ⚪ no human map of this song: EMPTY / D1 / D4 / D6 / ELEMENTS could not be asked; "
                 "only FLOW / D2 read against the song's onsets")
    if v.get("difficulty") and v.get("human_difficulty") and \
            v["difficulty"].lower() != v["human_difficulty"].lower():
        # ★2026-09-10: nobody had noticed that 1f913's only human map is an ExpertPlus, so
        # every density read on that song has been comparing two difficulties.
        L.append(f"# ⚠️ CROSS-DIFFICULTY: ours is {v['difficulty']}, the reference human map is "
                 f"{v['human_difficulty']} — EMPTY / D1 / D4 could not be asked (⚪), nor D6 "
                 f"over-dense, nor the density step at a drop. Measured: a top mapper's own "
                 f"Expert draws 7 EMPTY + 3 D4 + 1 D3 against his ExpertPlus")
    L.append("")
    margins = v.get("margins") or {}
    for ln in v["lines"]:
        head = f"{ln['state']} {ln['code']:<8s} {ln['name']:<38s}"
        if ln["n"] == 0:
            # ★A code that passed still says how much room it had, where the threshold is a
            # scalar — a pass at the line is a different fact from a pass (2026-09-13k/m).
            m = margins.get(ln["code"])
            L.append(head + (f" {m}" if m else ""))
            continue
        L.append(f"{head} {ln['n']} hit(s), {ln['share']:.0%} of bars — bars {ln['spans']}")
        L.append(f"{'':>13s}first: {ln['first']}")
        if ln["state"] == "🔴":
            first = ln["hits"][0]
            span = f"{first['bar']}-{first['end']}" if first["end"] != first["bar"] else str(first["bar"])
            L.append(f"{'':>13s}read:  score.py <map> --song {v['song']} --vs auto --bars {span}")
            rm = (v.get("red_margins") or {}).get(ln["code"])
            if rm:
                L.append(f"{'':>13s}margin: {rm}")
            L.append(f"{'':>13s}fix:   {ln['tool']}")
    L.append("")
    p = v["playability"]
    if p:
        cols = p.get("collisions") or []
        st = "🔴" if (p["violations"] or cols) else (
            "🟡" if (p.get("reset_warn") or p.get("duplicates")) else "✅")
        hr = p.get("human_resets")
        L.append(f"{st} PLAYABILITY  parity violations {p['violations']} · resets {p['resets']}"
                 + (f" (human {hr})" if hr is not None else "")
                 + f" · collisions {len(cols)}"
                 + (f" · same-colour duplicates {p['duplicates']}" if p.get("duplicates") else "")
                 + "  (unplayable is non-negotiable)")
        if cols:
            L.append(f"{'':>13s}two objects in one cell at one instant, bars "
                     + ", ".join(sorted({str(c[3]) for c in cols}, key=int)[:12])
                     + ("  …" if len({c[3] for c in cols}) > 12 else "")
                     + "  — mapedit.py move/delete one of each pair")
        if p.get("reset_warn"):
            L.append(f"{'':>13s}read:  mapedit.py <map> resets   — reconcile with ONE note per hand "
                     "(place / delete / flip … X), not a chain of flips")
    for i, ab in enumerate(v.get("absence") or []):
        L.append(f"{ab['state']} {'ABSENCE' if i == 0 else '':<13s}{ab['name']:<38s} {ab['text']}")
        if ab["state"] != "✅":
            L.append(f"{'':>13s}fix:   " + (
                "the human puts doubles at STEM ENTRIES (tutor.py --vocab: drums-in / bass-in "
                "→ doubles); autobuild --doubles-rate, or mapedit.py double at the entries"
                if ab["key"] == "doubles" else
                # 🔴`autobuild --lead-bias` was named here until 2026-09-12m and CANNOT fix
                # this: measured at 0.2 / 0.4 / 0.6 / 0.8 it yields **0 runs of 4+ every
                # time**, because the repeat counter is `period = max(2, round(1/bias))`,
                # which is 2 for every bias >= 0.4 — so the lead hand can never repeat twice
                # in a row by construction, and the knob also saturates at 0.4.
                "give one hand a passage: mapedit.py flip the colour of a run. ⚠️NOT "
                "--lead-bias (0 runs of 4+ at every value); mapctl's --runs holds a run but "
                "is a constant and autobuild does not expose it — see TODO P0.10"))
    un = v.get("unnamed")
    if un:
        L.append(f"{un['state']} UNNAMED      {un['text']}")
        if un.get("worst"):
            L.append(f"{'':>13s}worst: {un['worst']}")
        if un.get("window_bars"):
            L.append(f"{'':>13s}windows at bars {', '.join(str(b) for b in un['window_bars'][:10])}"
                     "  — python scripts/outlier_sweep.py local <map>")
    # ★No colour on this line since 2026-09-10d. The 50 % threshold that used to make it
    # ✅/🟡 was invented, and the difficulty control refuted it: on 1f333 a top mapper's OWN
    # other difficulty answers only **16/49** of the song's situations "his way" (both
    # directions), while our map answers 31/49 -- so 31/49 is not a weak score there. On
    # 1f8d6 his two difficulties agree 13/15 and our 4/15 really is poor. The number has no
    # absolute scale; it is a pointer to the bars that differ.
    L.append(f"📖 TUTOR"
             f"        {v['tutor']}"
             + ("" if not v["tutor_diffs"] else
                "  — differs at bars " + ", ".join(str(d["bar"]) for d in v["tutor_diffs"][:8])
                + (" …" if len(v["tutor_diffs"]) > 8 else "")
                + "  (tutor.py <song> --map <map>; --bars b-b+1 to copy)"))
    j = v["judge"]
    if j:
        if "error" in j:
            L.append(f"⚪ JUDGE        unavailable: {j['error'][:80]}")
        else:
            L.append(f"{'✅' if j['verdict'] == 'PASS' else '🔴'} JUDGE        {j['verdict']} p={j['p']:.3f}"
                     f" onset={j['onset']:.3f}"
                     + (f" — {'; '.join(j['why'])}" if j["why"] else "")
                     + ("  ⚠️deaf: no onset cache" if j["deaf"] else "")
                     + "  (typicality, not quality — a floor, never a rank)")
            if j["verdict"] != "PASS" and v["reds"] == 1:
                L.append("             the only red is the judge's gate: read its why in the score "
                         "(ON / ±ms columns) — his verdicts outrank the corpus median, the "
                         "alignment floor does not")
    L.append("")
    fix = [ln for ln in v["lines"] if ln["state"] == "🔴"]
    if v["ship"] == "NO":
        order = ", ".join(f"{ln['code']} (bars {ln['spans'].split(' …')[0]})" for ln in fix)
        if p and (p["violations"] or p.get("collisions")):
            what = ", ".join(w for w in (f"{p['violations']} violations" if p["violations"] else "",
                                         f"{len(p['collisions'])} collisions" if p.get("collisions") else "")
                             if w)
            order = f"PLAYABILITY ({what})" + (", " + order if order else "")
        j = v["judge"]
        if j and j.get("verdict") not in (None, "PASS"):
            order += (", " if order else "") + f"JUDGE ({'; '.join(j['why']) or 'p < 0.10'})"
        gone = [a["name"].split(" (")[0] for a in (v.get("absence") or []) if a["state"] == "🔴"]
        if gone:
            order += (", " if order else "") + f"ABSENCE ({', '.join(gone)}: not used at all)"
        L.append(f"SHIP? NO — {v['reds']} red. Fix in this order: {order}. Then run verdict.py again.")
    else:
        note = (f" {v['yellows']} yellow — read them before shipping." if v["yellows"] else
                " nothing located.")
        deaf = [ln["code"] for ln in v["lines"] if ln["state"] == "⚪"]
        if deaf:
            note += f" 🟡 {len(deaf)} of {len(v['lines'])} checks COULD NOT RUN ({', '.join(deaf)})."
        L.append(f"SHIP? YES —{note} A clean page means no LOCATED defect; the tutor line and a "
                 f"listen are what is left.")
    return "\n".join(L)


def _tutor_ok(word: str) -> bool:
    """⚠️RETIRED 2026-09-10d -- kept only so an old --json consumer does not break.

    "At least half the situations his way" was an invented threshold. Measured on the
    difficulty controls: a top mapper's own ExpertPlus answers **16 of 49** of 1f333's
    situations the way his Expert does (and 16/49 the other way round), against our map's
    31/49 on the same song. A rule that calls a good human's map 🟡 and ours ✅ is not a rule.
    """
    m = re.match(r"(\d+)/(\d+)", word)
    return bool(m) and int(m.group(2)) > 0 and int(m.group(1)) / int(m.group(2)) >= 0.5


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", type=pathlib.Path, help="map zip (or a score.py --npz file)")
    ap.add_argument("--song", help="song id (default: the 4-6 hex id in the file name)")
    ap.add_argument("--vs", default="auto", help="reference human map: zip, corpus id, or 'auto'")
    ap.add_argument("--no-bench", action="store_true",
                    help="skip the reader-agreement line (saves ~5 s)")
    ap.add_argument("--json", type=pathlib.Path, help="also write the verdict as JSON")
    a = ap.parse_args()
    v = verdict(a.src, a.song, a.vs, with_bench=not a.no_bench)
    print(render(v))
    if a.json:
        a.json.write_text(json.dumps(v, indent=1, default=str))
    return 1 if v["ship"] == "NO" else 0


if __name__ == "__main__":
    sys.exit(main())
