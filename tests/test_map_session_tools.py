"""The map session's own tools: past steps, blanking bars, the check page and blind pairs' building blocks."""
import json
import pathlib
import sys
import zipfile

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "agent_mapper"))
import check as CK  # noqa: E402
import session as SE  # noqa: E402


@pytest.fixture
def sess(tmp_path, monkeypatch):
    monkeypatch.setattr(SE, "SESSIONS", tmp_path)
    d = tmp_path / "t-Expert"
    (d / "snap").mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"song": "t", "difficulty": "Expert", "bpm": 120.0, "phase": 0.0, "njs": 16}))
    info = {"_beatsPerMinute": 120.0, "_difficultyBeatmapSets": []}
    with zipfile.ZipFile(d / "map.zip", "w") as z:
        z.writestr("Info.dat", json.dumps(info))
        z.writestr("ExpertStandard.dat", json.dumps({"version": "3.3.0", "basicBeatmapEvents": [], "colorBoostBeatmapEvents": []}))
    return SE.Session("t-Expert")


def do(s, lines, why):
    out = SE.do(s, [x for ln in lines for x in SE.expand(ln)], why)
    assert "✗" not in out, out


def cuts(s):
    return [(s.addr(n["b"]), "LR"[n["c"]]) for n in s.map().notes]


def test_past_step_is_the_map_after_that_step(sess):
    do(sess, ["1.1.0 L10↓ kick"], "a")
    do(sess, ["1.2.0 R20↓ snare"], "b")
    do(sess, ["2.1.0 L01↖ kick"], "c")
    n = [r["n"] for r in sess._hist() if r["why"] in "abc"]
    assert cuts(SE.Session(f"t-Expert@{n[0]}")) == [("1.1.0", "L")]
    assert cuts(SE.Session(f"t-Expert@{n[1]}")) == [("1.1.0", "L"), ("1.2.0", "R")]
    assert cuts(SE.Session(f"t-Expert@{n[2]}")) == cuts(sess)


def test_past_step_is_read_only_and_must_exist(sess):
    do(sess, ["1.1.0 L10↓ kick"], "a")
    n = sess._hist()[-1]["n"]
    with pytest.raises(SE.OpError, match="read only"):
        SE.do(SE.Session(f"t-Expert@{n}"), ["1.2.0 R20↓ snare"], "no")
    with pytest.raises(SE.OpError, match="no step"):
        SE.Session("t-Expert@999")


def test_an_undone_step_is_refused(sess):
    do(sess, ["1.1.0 L10↓ kick"], "a")
    do(sess, ["1.2.0 R20↓ snare"], "b")
    n = sess._hist()[-1]["n"]
    SE.undo(sess)
    with pytest.raises(SE.OpError, match="undone"):
        SE.Session(f"t-Expert@{n}")


def test_blank_takes_notes_and_arcs_and_keeps_lights(sess):
    do(sess, ["1.1.0 L10↓ kick", "2.1.0 L01↖ vocals", "2.2.0 R20↓ snare", "3.1.0 L10↓ kick",
                 "arc 1.1.0 L 2.1.0", "light 2.1.0 left fL"], "a")
    do(sess, ["blank 2-2"], "retype")
    m = sess.map()
    assert cuts(sess) == [("1.1.0", "L"), ("3.1.0", "L")]
    assert m.dat["sliders"] == [] and len(m.dat["basicBeatmapEvents"]) == 1
    assert list(CK.dark_flashes(m).values()) == [["left"]]


def test_blank_one_hand(sess):
    do(sess, ["2.1.0 L01↖ R31↗ kick"], "a")
    do(sess, ["blank 2 L"], "left only")
    assert cuts(sess) == [("2.1.0", "R")]


def test_idle_hand_needs_the_other_one_busy():
    sw = [{"b": b, "c": 0} for b in (0, 8)] + [{"b": b, "c": 1} for b in (1, 2, 3, 4)]
    assert CK.idle(sw, .5) == [(0, 8, 0)]
    assert CK.idle(sw[:2] + sw[2:4], .5) == []


def test_name_changes_the_sound_and_nothing_else(sess):
    do(sess, ["1.1.0 L10↓ R20↓ kick"], "a")
    was = [{k: n[k] for k in "bxycd"} for n in sess.map().notes]
    do(sess, ["name 1.1.0 R e.gtr"], "read again")
    now = sess.map().notes
    assert [{k: n[k] for k in "bxycd"} for n in now] == was
    assert [n["customData"]["snd"] for n in now] == ["kick", "e.gtr"]
    assert "✗" in SE.do(sess, ["name 1.3.0 kick"], "nothing there")


def test_a_stack_is_shown_as_one_marked_swing(sess):
    m = sess.map()
    m.dat["colorNotes"] = [{"a": 0, "b": 0.0, "c": 1, "x": 2, "y": y, "d": 8} for y in (1, 2)] + [{"a": 0, "b": 1.0, "c": 1, "x": 2, "y": 0, "d": 1}]
    row = next(r for r in SE._map_rows(sess, m, {})(1, 0.0, sess.spb / 4, 16, 8) if r.startswith("R map"))
    assert row.split()[2].startswith("22•²") and "²" not in row.split()[6]


def blocks(s, beat):
    return sorted((n["x"], n["y"], n["d"]) for n in s.map().notes if abs(n["b"] - beat) < .01)


def test_a_stack_is_one_swing_to_every_edit(sess):
    do(sess, ["1.1.0 L10↓ R20+21↓ kick", "1.2.0 R31↗ kick"], "write")
    assert blocks(sess, 0) == [(1, 0, 1), (2, 0, 1), (2, 1, 1)]
    do(sess, ["cell 1.1.0 R 3,0"], "shift both")
    assert blocks(sess, 0) == [(1, 0, 1), (3, 0, 1), (3, 1, 1)]
    do(sess, ["cut 1.1.0 R ↑"], "turn both")
    assert blocks(sess, 0)[1:] == [(3, 0, 0), (3, 1, 0)]
    do(sess, ["move 1.1.0 R 1.3.0"], "move both")
    assert blocks(sess, 0) == [(1, 0, 1)] and len(blocks(sess, 2)) == 2
    do(sess, ["1.3.0 R20↓ kick"], "retype as one block")
    assert blocks(sess, 2) == [(2, 0, 1)]


def test_a_stack_off_the_cut_or_the_grid_is_reported(sess):
    do(sess, ["1.1.0 R20+21↓ kick"], "write")
    assert "leave the grid" in SE.do(sess, ["cell 1.1.0 R 2,2"], "too high")
    assert "not in line" in SE.do(sess, SE.expand("1.2.0 L10+20↓ kick"), "sideways")
    assert "is taken" in SE.do(sess, ["stack 1.1.0 R 2,1"], "again")


def test_thin_walls_and_a_roll(sess):
    do(sess, ["wall 1.1.0 16ms 0 2,3", "walls 1.3.0 1.4.0 3"], "scenery")
    w = sess.map().dat["obstacles"]
    assert len(w) == 9 and all(o["d"] * sess.spb < .02 for o in w)
    assert [o["b"] for o in w if o["x"] == 3] == [2 + i / 8 for i in range(8)]
    do(sess, ["unwall 1.3.0 1.4.0"], "gone")
    assert len(sess.map().dat["obstacles"]) == 1


def test_the_check_page_reads_a_full_passage(sess, monkeypatch):
    """Every line of the page runs, not only the ones for an empty map; the up cut line counts rows."""
    import math
    cut = {0: (1, [1, 0], 270), 1: (0, [2, 0], 270), 2: (1, [0, 1], 135), 3: (0, [3, 2], 45)}      # sub: (is left, cell, degrees)
    lines, sw = [], []
    for bar in range(1, 5):
        for beat in range(1, 5):
            for sub, op in enumerate(("L10↓ kick", "R20↓ hat", "L01↖ snare", "R32↗ hat")):
                lines.append(f"{bar}.{beat}.{sub} {op}")
                left, (x, y), deg = cut[sub]
                c, s = 0.4 * math.cos(math.radians(deg)), 0.4 * math.sin(math.radians(deg))
                sw.append({"b": sess.beat(f"{bar}.{beat}.{sub}"), "c": 0 if left else 1, "fore": deg == 270, "dir": float(deg), "entry": [x / 4 - c, y / 3 - s],
                           "exit": [x / 4 + c, y / 3 + s], "rot": 0, "repo": 0, "strain": 0, "hit": 0, "reset": False, "ebpm": 0, "diff": 0, "tech": 0,
                           "linear": True, "pattern": "Single", "cells": [[x, y]]})
    do(sess, lines, "a")
    monkeypatch.setattr(sess, "swings", lambda: sw)
    monkeypatch.setattr(sess, "_sc", {}, raising=False)
    monkeypatch.setattr(CK, "bare_snares", lambda *a: (0, []))          # no song in this fixture
    page = CK.report(sess, "1-4")
    assert "up cuts that start in the top row 0.50, middle 0.50, bottom 0.00" in page


def test_restore_brings_back_only_those_bars(sess):
    do(sess, ["1.1.0 L10↓ kick", "2.1.0 R20↓ kick"], "a")
    do(sess, ["1.2.0 R31↗ hat", "arc 1.2.0 R 2.1.0"], "b")
    n = sess._hist()[-1]["n"]
    do(sess, ["blank 1-2", "1.3.0 L01↖ hat", "2.3.0 R32↗ hat", "3.1.0 L10↓ kick"], "c")
    do(sess, [f"restore 1-1 {n}"], "d")
    assert cuts(sess) == [("1.1.0", "L"), ("1.2.0", "R"), ("2.3.0", "R"), ("3.1.0", "L")]
    assert len(sess.map().dat["sliders"]) == 1


def test_a_return_is_recognised_even_with_one_cut_less():
    import returns as RT
    a = {("1.0", 0, 1, 0, 1), ("1.2", 0, 0, 1, 4), ("2.0", 1, 2, 0, 1), ("3.0", 1, 3, 1, 5), ("4.0", 0, 1, 0, 1)}
    flip = {(t, 1 - c, 3 - x, y, RT.MIRROR[d]) for t, c, x, y, d in a}
    assert RT.answer(a, set(a)) == "same" and RT.answer(a, flip) == "mirror"
    assert RT.answer(a, set(sorted(a)[1:])) == "nearly same"
    assert RT.answer(a, {(t, c, x, y, 8) for t, c, x, y, d in a}) == "rhythm"
    assert RT.answer(a, {("1.1", 0, 1, 0, 1)}) == "new" and RT.answer(a, set()) == "empty"


def test_twins_find_the_bar_that_sounds_the_same():
    import numpy as np
    import returns as RT
    e = np.eye(4)
    t = RT.twins(np.stack([e[0], e[1], e[2], e[0], e[1], e[2]]))
    assert t[0] is None and [x[0] for x in t[3:]] == [0, 1, 2] and t[4][1] == 1.0


def test_a_return_counts_against_any_earlier_bar_that_sounds_the_same():
    import numpy as np
    import returns as RT
    v = np.array([1.0, 0.0])
    F = np.stack([v, v, v])
    riff, other = {("1.0", 0, 1, 0, 1), ("2.0", 1, 2, 0, 1)}, {("1.2", 0, 0, 2, 0), ("3.0", 1, 3, 2, 0)}
    bars = [riff, other, riff]
    assert RT.best_answer(F, 2, 1, lambda k: bars[k]) == (0, "same")
    assert RT.best_answer(F, 1, 0, lambda k: bars[k]) == (0, "new")


def test_light_cut_length_is_read_as_typed():
    """cutN once lost its first digit, so every held light went out after one 16th."""
    assert SE._expand_light("@33.1.0 left onR cut8")[-1] == "light 33.3.0 left off"
    assert SE._expand_light("@33.1.0 left fR cut10")[-1] == "light 33.3.2 left off"
    assert SE._expand_light("@33.1.0 left fR cut")[-1] == "light 33.1.1 left off"
