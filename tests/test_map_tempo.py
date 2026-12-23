"""A song on a click keeps its fixed grid; a band that wanders is followed, and the map file plays back in real time."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "agent_mapper"))
import tempomap as TM  # noqa: E402


def _drums(tempo):
    """Four minutes of kick, snare and eighth hats at `tempo(beat)`; returns hits, beat times."""
    rng = np.random.default_rng(1)
    t, beats = .4, []
    while t < 200:
        beats.append(t)
        t += 60 / tempo(len(beats))
    hits = []
    for i, (a, b) in enumerate(zip(beats, beats[1:])):
        hits += [[a + rng.normal(0, .005), "snare" if i % 2 else "kick", 1.0], [a, "hat", .5], [(a + b) / 2, "hat", .5]]
        if i % 4 == 2:
            hits.append([(a + b) / 2, "kick", .8])
    return sorted(hits), np.array(beats)


def _grid(bpm, phase=.4):
    return {"bpm": bpm, "spb": 60 / bpm, "phase": phase, "bar_s": 240 / bpm}


def test_a_click_track_is_left_alone():
    hits, _ = _drums(lambda i: 128)
    assert TM.track(hits, _grid(128), 200) == ([], 128)


def test_a_wandering_band_is_followed_and_written_out():
    hits, beats = _drums(lambda i: 124 + 5 * np.sin(i / 60))
    warp, bpm = TM.track(hits, _grid(124), 200)
    assert warp
    s = TM.to_straight(warp, beats) * bpm / 60
    r = s - s[0]
    assert np.abs(r - np.arange(len(r))).max() < .06                       # every real beat is a whole beat
    assert np.allclose(TM.to_real(warp, TM.to_straight(warp, beats)), beats, atol=1e-3)
    back = TM.beat_clock(TM.bpm_events(warp, bpm), bpm, {"bpm": 60, "spb": 1.0, "warp": []})    # file beats to seconds
    assert np.allclose([back(x) for x in s], beats, atol=2e-3)


def test_a_map_file_is_read_with_the_session_views(tmp_path, monkeypatch):
    """A zip opens as a read-only map in the score's beats; nothing can be written to it."""
    import json
    import zipfile

    import pytest
    import session as SE
    import study
    z = tmp_path / "some map.zip"
    info = {"_beatsPerMinute": 120, "_songFilename": "song.ogg", "_difficultyBeatmapSets": [{"_beatmapCharacteristicName": "Standard",
            "_difficultyBeatmaps": [{"_difficulty": d, "_noteJumpMovementSpeed": 16, "_beatmapFilename": f"{d}.dat"} for d in ("Easy", "Hard")]}]}
    dat = {"version": "3.3.0", "colorNotes": [{"b": 8.01, "x": 2, "y": 0, "c": 1, "d": 1}]}
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("Info.dat", json.dumps(info))
        f.writestr("Easy.dat", json.dumps(dat))
        f.writestr("Hard.dat", json.dumps(dat))
    monkeypatch.setattr(study, "OUT", tmp_path / "out")
    monkeypatch.setattr(study.SS, "load", lambda spec: {"grid": {"bpm": 60.0, "spb": 1.0, "phase": 0.0, "bar_s": 4.0, "n_bars": 4}})
    s = study.Study(str(z), "")
    assert s.meta["difficulty"] == "Hard"
    assert s.addr(s.map().notes[0]["b"]) == "2.1.0"                  # beat 8 at 120 BPM = second 4, a few ms late
    with pytest.raises(SE.OpError):
        SE.main([str(z), "undo"])


def test_a_note_behind_its_own_cut_is_a_hook():
    import strokes
    sw = lambda b, y, up: {"c": 1, "b": b, "cells": [[2, y]], "entry": [.3, 0 if up else 1], "exit": [.3, 1 if up else 0]}  # noqa: E731
    assert strokes.along([sw(0, 0, False), sw(1, 2, True)], .3)[0][0] > 1.99          # down low, up high: the arm travels with the cut
    assert strokes.along([sw(0, 2, False), sw(1, 0, True)], .3)[0][0] < -1.99         # down high, up low: past the note and back
