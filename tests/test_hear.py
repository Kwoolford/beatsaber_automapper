"""The listening chain on made-up audio: no song, no separator and no instrument names needed."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "agent_mapper"))
import sounds as S  # noqa: E402
import voices as V  # noqa: E402

SR, SPB = S.SR, .5
trained = pytest.mark.skipif(not pathlib.Path(S.__file__).with_name("ear_judge.npz").exists(), reason="the judge is trained locally")


def ping(times, hz, amp=.3, ring=.12, dur=17.0, noise=False):
    y = np.zeros(int(dur * SR), np.float32)
    t = np.arange(int(4 * ring * SR)) / SR
    rng = np.random.default_rng(0)
    for x in times:
        i = int(x * SR)
        w = (rng.normal(size=len(t)) if noise else np.sin(2 * np.pi * hz * t) + .5 * np.sin(4 * np.pi * hz * t)) * np.exp(-t / ring) * amp
        y[i:i + len(w)] += w[:len(y) - i].astype(np.float32)
    return y


@pytest.fixture(scope="module")
def heard():
    beat = np.arange(1, 33) * SPB
    tune = np.arange(4, 60) * SPB / 2 + SPB
    a, b = ping(beat, 0, .4, .03, noise=True), ping(tune, 660)
    H = S.find({"x": a, "y": b, "leak": .03 * a})
    g = V.Grid(np.arange(33) * SPB)
    vs = V.split(H["sounds"])
    T = V.table(vs, H, g)
    return H, g, vs, T, beat, tune


@trained
def test_every_sound_is_found_on_time(heard):
    H, *_, beat, tune = heard
    for src, want in (("x", beat[beat < 16.5]), ("y", tune)):
        got = np.array([q["t"] for q in H["sounds"] if q["src"] == src and q["sure"] >= .5 and q["heard"] >= V.HEARD])
        assert np.mean([np.abs(got - w).min() < .03 for w in want]) > .9
        assert np.mean([np.abs(want - q).min() < .03 for q in got]) > .9


@trained
def test_bleed_is_small_or_marked(heard):
    leak = [q for q in heard[0]["sounds"] if q["src"] == "leak" and q["sure"] >= .5 and q["heard"] >= V.HEARD and not q["copy"]]
    assert not leak


@trained
def test_tone_and_noise_are_told_apart(heard):
    H = heard[0]
    med = {k: np.median([q["tone"] for q in H["sounds"] if q["src"] == k and q["sure"] >= .5]) for k in "xy"}
    assert med["x"] < V.TONE < med["y"]


@trained
def test_the_tune_leads_and_the_pulse_drives(heard):
    H, g, vs, T, *_ = heard
    C = V.cues(vs, T, g, [(1, 7)])
    r = V.roles(vs, T, g, [(1, 7)], C)[0]
    role = {vs[v][0]["src"]: x["role"] for v, x in r.items() if not v.startswith("_") and x["role"] in ("lead", "drive")}
    assert role == {"y": "lead", "x": "drive"}


@trained
def test_rhythm_in_words(heard):
    _, g, vs, *_ = heard
    y = next(xs for xs in vs.values() if xs[0]["src"] == "y")
    assert V.rhythm(y, g, 2, 5) == [(8, 20, "8ths")]


@trained
def test_a_grid_that_does_not_fit_is_reported(heard):
    H, g, *_ = heard
    assert not V.grid_doubt(H["sounds"], g)
    assert "DOES NOT FIT" in V.grid_doubt(H["sounds"], V.Grid(np.arange(33) * SPB * 1.03), span=2)


def test_no_instrument_is_named():
    code = "".join((pathlib.Path(S.__file__).with_name(f)).read_text().lower() for f in ("sounds.py", "voices.py"))
    body = "\n".join(x.split("#")[0] for x in code.splitlines())
    import re
    body = re.sub(r'"""[\s\S]*?"""', "", body)
    assert not [w for w in ("guitar", "drum", "vocal", "piano", "bass", "strings", "synth", "kick", "snare") if w in body]


def test_a_sound_that_swells_on_the_beat_is_seen():
    """A pad that ducks and swells has no attack; a struck note dies away and must not be mistaken for one."""
    g = V.Grid(np.arange(33) * SPB)
    t = np.arange(int(17 * SR)) / SR
    pad = .3 * np.sin(2 * np.pi * 440 * t) * (.1 + .9 * np.minimum((t % SPB) / (.4 * SPB), 1))
    got = V.moves({"pad": pad, "hit": ping(np.arange(0, 32) * SPB, 660)}, SR, g, 1, 5)
    assert [r["src"] for r in got] == ["pad"]
