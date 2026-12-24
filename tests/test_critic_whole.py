"""`critic.py whole`: one map for one reader, with every bar in it and nothing that names the map."""
import pathlib
import sys
import types

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "agent_mapper"))
import critic as C  # noqa: E402
import pace  # noqa: E402
import preview  # noqa: E402


@pytest.fixture
def fake(tmp_path, monkeypatch):
    pic = tmp_path / "sheet with space.png"
    pic.write_bytes(b"png")
    seen = []

    def sheet(s, b0, b1, width, motion):
        seen.append((b0, b1))
        return f"{pic}  (bars {b0}-{b1}: how to read it)"
    s = types.SimpleNamespace(id="secret-name", meta={"difficulty": "Hard"}, swings=lambda: [{"b": 0.0}, {"b": 72.0}],
                              addr=lambda b: f"{int(b) // 4 + 1}.1.0", bar_range=lambda x: tuple(map(int, x.split("-"))))
    monkeypatch.setattr(C, "pin", lambda x: x)
    monkeypatch.setattr(C.SE, "Session", lambda x: s)
    monkeypatch.setattr(C, "packet", lambda *a: (f"bars {a[3]}", None))
    monkeypatch.setattr(pace, "report", lambda s: "pace")
    monkeypatch.setattr(preview, "sheet", sheet)
    return seen


def test_every_bar_is_in_the_folder_and_the_map_is_not_named(tmp_path, fake):
    out = tmp_path / "o"
    assert C.main(["whole", str(out), "secret-name"]) == 0
    assert fake == [(1, 16), (17, 19)]
    assert sorted(p.name for p in out.iterdir()) == ["ASK.md", "map.txt", "motion_001-016.png", "motion_017-019.png", "pace.txt"]
    assert "bars 1-19" in (out / "map.txt").read_text()
    assert not any("secret-name" in p.read_text() for p in out.glob("*.[mt]*") if p.suffix in (".md", ".txt"))


def test_a_folder_in_use_is_refused(tmp_path, fake):
    (tmp_path / "x").write_text("mine")
    with pytest.raises(SystemExit, match="already holds"):
        C.main(["whole", str(tmp_path), "secret-name"])
