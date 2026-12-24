import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "agent_mapper"))
import missing as MI  # noqa: E402


def test_a_figure_every_other_map_has_is_reported_and_one_i_use_is_not(monkeypatch):
    monkeypatch.setattr(MI.ST, "key", lambda x: x["k"])
    x = lambda b, c, k: {"b": b, "c": c, "k": k}  # noqa: E731
    cross = [x(0, 0, (1, 0, "↙")), x(.5, 1, (1, 0, "↙"))]
    other = [x(8, 0, (2, 0, "↓")), x(8.5, 0, (2, 2, "↑"))]
    human = [(cross + other, .488)] * 3
    got = MI.missing(other, .488, human, 2)
    assert [MI.text(g[3]) for g in got] == ["A 10↙, an 8th later B 10↙"]
    assert MI.missing(cross + other, .488, human, 2) == []
