import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "agent_mapper"))
import hands  # noqa: E402


def swing(b, c, cell, fore=True):
    return {"b": b, "c": c, "cells": [cell], "fore": fore}


def test_crossings_need_the_other_arm_still_low_on_the_far_side():
    x = [swing(0, 0, (2, 0)), swing(.5, 1, (1, 0))]
    assert hands.crossings(x, .488) == [(.5, 1)]
    lifted = [swing(0, 0, (2, 0)), swing(.25, 0, (0, 1), False), swing(.5, 1, (1, 0))]
    assert hands.crossings(lifted, .488) == []
    assert hands.crossings([swing(0, 0, (1, 0)), swing(.5, 1, (2, 0))], .488) == []      # each on its own side
    assert hands.crossings([swing(0, 0, (2, 0)), swing(4, 1, (1, 0))], .488) == []       # long gone
