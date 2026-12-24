"""Two faults a player hit that `check` used to call clean (M124)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "agent_mapper"))
import check as CK  # noqa: E402


def n(b, c, x, y, d):
    return {"b": b, "c": c, "x": x, "y": y, "d": d}


def test_a_swing_that_starts_in_the_other_hands_block():
    assert CK.through([n(1, 0, 2, 0, 7), n(1, 1, 3, 1, 5)]) == [(1, "R")]


def test_ordinary_pairs_are_fine():
    assert CK.through([n(1, 0, 1, 0, 1), n(1, 1, 2, 0, 1), n(2, 0, 1, 0, 7), n(2, 1, 3, 1, 5)]) == []


def test_a_cut_just_under_a_wall_and_one_a_lane_away():
    wall = [{"b": 4, "d": .05, "x": 0, "y": 2, "w": 1, "h": 3}]
    assert CK.walled([n(4, 0, 0, 1, 4), n(4, 1, 2, 1, 5), n(5, 0, 0, 1, 4)], wall, .5) == [(4, "L")]
