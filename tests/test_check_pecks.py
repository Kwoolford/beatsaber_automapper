import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "agent_mapper"))
import check  # noqa: E402


def swing(b, c, cell):
    return {"b": b, "c": c, "cells": [cell]}


def test_pecks_lists_only_quick_cuts_in_the_same_cell():
    sw = [swing(0, 0, (1, 0)), swing(.25, 0, (1, 0)),      # quick, same cell
          swing(1, 0, (1, 0)), swing(1.25, 0, (1, 1)),     # quick, a row up
          swing(0, 1, (2, 0)), swing(1, 1, (2, 0))]        # same cell, slow
    assert check.pecks(sw, .488) == [(.25, 0)]
