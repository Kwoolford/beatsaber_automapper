"""The hand-set grid (agent_mapper/handgrid.py): half-read tempos can be corrected, and nothing else moves."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "agent_mapper"))
import handgrid as H  # noqa: E402


def score(bpm=85.5, true=171.0, early=.025, dur=60.0):
    beat = 60 / true
    t = np.arange(0, dur, beat) - early
    hits = [[float(x), "kick" if i % 2 == 0 else "snare", 1.0] for i, x in enumerate(t)]
    spb = 60 / bpm
    return {"song": "x", "dur": dur, "stems": {"drums": {"hits": hits}},
            "grid": {"bpm": bpm, "phase": 0.0, "spb": spb, "bar_s": 4 * spb, "beats_per_bar": 4, "n_bars": 22, "source": "fit"},
            "sections": [{"label": "A", "bar0": 1, "bars": 10, "t0": 0.0, "t1": 28.0, "repeat_of_bar": None},
                         {"label": "B", "bar0": 11, "bars": 12, "t0": 28.0, "t1": 60.0, "repeat_of_bar": None}]}


def test_the_double_tempo_wins_when_the_fit_read_half():
    best = H.candidates(score())[0]
    assert best["bpm"] == 171.0 and best["on_beat"] > .95


def test_a_grid_opens_on_the_first_downbeat_of_the_song():
    g = H.make(score(), 120.0, 9.5, 60.0)                     # bars of 2 s, one of them starting at 9.5
    assert g["phase"] == pytest.approx(1.5) and g["n_bars"] == 30
    assert H.make(score(), 120.0, 1.95, 60.0)["phase"] == pytest.approx(-.05)


def test_sections_keep_their_times_on_the_new_grid():
    sc = score()
    g = H.make(sc, 171.0, 0.0, 60.0)
    out = H.apply(sc, {"grid": g, "levels": {}, "energy": [], "heard": {}})
    assert [s["bar0"] for s in out["sections"]] == [1, 21] and [s["label"] for s in out["sections"]] == ["A", "B"]
    assert sum(s["bars"] for s in out["sections"]) == g["n_bars"]


@pytest.mark.parametrize("bad", ["171", "fast@1", "0@1", "171@-2", "nan@1"])
def test_nonsense_is_refused(bad):
    with pytest.raises(SystemExit):
        H.parse(bad)


def test_a_snare_nobody_cuts_is_listed():
    import check as C
    sc = {"grid": {"phase": 0.0, "spb": .5}, "stems": {"drums": {"hits": [[.5, "snare", 1.0], [1.5, "snare", 1.0], [2.5, "snare", 1.0]]}}}
    notes = [{"b": b} for b in (0, 1, 2, 2.5)]              # bar 1 plays, cuts 2 but not 4; bar 2 is empty, so its snare does not count
    assert C.bare_snares(notes, 0.0, sc) == (2, [12])


def test_a_grid_is_not_condemned_when_another_instrument_keeps_time():
    import songscore as SS
    g = {"phase": 0.0, "spb": .5}
    steady = {"notes": [[i * .25 - .012] for i in range(200)]}            # 8ths, 12 ms early
    loose = {"notes": [[i * .2371] for i in range(200)]}
    assert SS._keeps_time({"grid": g, "stems": {"piano": steady, "wind": loose}})[0] == "piano"
    assert SS._keeps_time({"grid": g, "stems": {"wind": loose}}) is None
