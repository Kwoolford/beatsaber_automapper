"""`focus` finds the strikes of an instrument and says who enters or leaves (made-up audio, no song needed)."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "agent_mapper"))
import focus as F  # noqa: E402


def test_strikes_show_up_as_attacks():
    sr = 22050
    y = np.zeros(sr * 2, np.float32)
    t = np.arange(int(.1 * sr)) / sr
    for at in (.5, 1.0, 1.5):
        i = int(at * sr)
        y[i:i + len(t)] += (np.sin(2 * np.pi * 440 * t) * np.exp(-t * 30)).astype(np.float32)
    f = F.flux(y, sr)
    hit = f[int(1.0 * sr / F.HOP) - 5:int(1.0 * sr / F.HOP) + 6].max()
    assert hit > 5 * max(float(f[int(.8 * sr / F.HOP)]), .01)


def test_enters_leaves_and_grows():
    h = {"db": {"g": np.array([-60., -60., -20., -20., -60.])}}
    assert [F.change(h, "g", b) for b in (3, 4, 5)] == ["ENTERS", "", "LEAVES"]


def test_row_groups_by_beat():
    assert F.row(["#", " ", "+", "."] * 2) == "# +.|# +."
