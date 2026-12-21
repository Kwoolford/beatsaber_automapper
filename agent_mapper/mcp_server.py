#!/usr/bin/env python
"""The map toolkit as an MCP server (stdio), so any agent harness can map with it (docs/TOOLKIT_PLAN.md v0.2).

No dependencies beyond this repo: a small JSON-RPC 2.0 loop speaking the Model Context Protocol's tool
subset (initialize, tools/list, tools/call, ping). Every tool is a thin call into `songscore.py` (ears)
and `session.py` (eyes and hands); the CLI and the server give the same answers.

Register it with a harness, from the repo root, e.g. for Claude Code:
    claude mcp add beatsaber-toolkit -- .venv/bin/python agent_mapper/mcp_server.py
or any MCP client: command `.venv/bin/python`, args `["agent_mapper/mcp_server.py"]`, cwd = the repo.
"""

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PROTOCOL = "2025-06-18"
OUT = sys.stdout


def _s(desc: str, **props) -> dict:
    req = [k for k, v in props.items() if not v.pop("optional", False)]
    return {"description": desc, "inputSchema": {"type": "object", "properties": props, "required": req}}


STR = lambda d, **k: {"type": "string", "description": d, **k}  # noqa: E731
INT = lambda d, **k: {"type": "integer", "description": d, **k}  # noqa: E731
BOOL = lambda d, **k: {"type": "boolean", "description": d, **k}  # noqa: E731

TOOLS = {
    "song_overview": _s("The song, one row per bar: section (with repeats), energy 0-9, and which of the 12 "
                        "instruments play (level vs the mix, dB). Separates the song the first time (~4 min).",
                        song=STR("song id (e.g. 1fa93), a name in data/test_songs, or an audio path")),
    "song_bars": _s("What every instrument does in bars a-b: drums as K/S/H/C, pitched stems as notes on "
                    "1/16 cells (sub=3 triplets), lyric words, sections.",
                    song=STR("song id or path"), bars=STR("e.g. '33-36'"),
                    sub=INT("cells per beat (4 = 1/16, 3 = triplets, 2 = 1/8)", optional=True)),
    "song_describe": _s("Whole-song facts per instrument: how many notes or hits, pitch range, bars where audible.",
                        song=STR("song id or path")),
    "session_new": _s("Start a map session: an empty, playable map on the song's grid for one difficulty.",
                      song=STR("song id or path"),
                      difficulty=STR("Easy|Normal|Hard|Expert|ExpertPlus", optional=True),
                      name=STR("session id (default <song>-<difficulty>)", optional=True),
                      force=BOOL("start over if it exists", optional=True)),
    "session_list": _s("Every map session that exists."),
    "session_do": _s("Apply ops as one step (one undo), with the reason. Every op is applied; facts it "
                     "introduces (parity break, same-hand gap < 150 ms, note in a wall, two notes in one cell) "
                     "are reported, never refused. Ops, one per line: note A H x,y CUT | del A [H] | cut A H CUT | "
                     "cell A H x,y | move A H A2 [x,y] [CUT] | bomb A x,y | unbomb A [x,y] | "
                     "wall A0 A1 x [w] [full|crouch|y,h] | unwall A | arc A H A2 [mid] | chain A H x,y A2 [slices] | "
                     "copy a-b c [mirror] | clear a-b | mirror a-b. A = bar.beat.sub (33.2.1, 33.2.1/3 triplet), "
                     "H = L|R, x 0-3 left→right, y 0-2 bottom→top, CUT = ↑↓←→↖↗↙↘• or U D L R UL UR DL DR X.",
                     session=STR("session id"), ops=STR("op lines, newline-separated"),
                     why=STR("why this step (kept in the history)")),
    "session_view": _s("Bars a-b: the song's instrument rows with the map's left/right hands (cell, cut, "
                       "forehand/backhand, ! = parity break), bombs and walls on the same cells.",
                       session=STR("session id"), bars=STR("e.g. '33-36'"),
                       sub=INT("cells per beat", optional=True),
                       map_only=BOOL("hide the song rows", optional=True)),
    "session_stats": _s("Notes, bombs, walls, arcs, chains; NPS and empty bars per section; fact counts.",
                        session=STR("session id")),
    "session_undo": _s("Undo the last step.", session=STR("session id")),
    "session_history": _s("The last steps: ops, why, facts each introduced.", session=STR("session id"),
                          last=INT("how many", optional=True)),
    "session_plan": _s("Read the session's plan; set it or add a dated line.", session=STR("session id"),
                       set=STR("replace the plan with this text", optional=True),
                       add=STR("append this line", optional=True)),
    "session_preview": _s("Write a 3D preview page (song + map, from a bar) and return its path for a browser.",
                          session=STR("session id"), bar=INT("start bar", optional=True)),
    "page_inbox": _s("What users asked for on the page (page.py serve): new map requests and feedback on bar "
                     "ranges that the agent has not answered yet."),
    "page_reply": _s("Answer a page request: say what you did or will do; set its status and link the session.",
                     request=STR("request id from page_inbox"), text=STR("the reply the user reads"),
                     status=STR("planning|building|ready|done", optional=True),
                     session=STR("the map session for this request", optional=True)),
    "session_export": _s("Copy the map zip out (and optionally install it into the game's custom levels).",
                         session=STR("session id"), install=BOOL("install into the game", optional=True)),
}


def call(name: str, a: dict) -> str:
    import session as SE
    import songscore as SS
    if name == "song_overview":
        return SS.overview_text(SS.load(a["song"]))
    if name == "song_bars":
        sc = SS.load(a["song"])
        b0, _, b1 = a["bars"].partition("-")
        return SS.bars_text(sc, int(b0), int(b1 or b0), sub=int(a.get("sub", 4)))
    if name == "song_describe":
        return SS.describe_text(SS.load(a["song"]))
    if name == "session_new":
        s = SE.new(a["song"], a.get("difficulty", "Expert"), a.get("name"), bool(a.get("force", False)))
        return f"session {s.id}: {s.meta['bpm']:.2f} BPM, {s.score['grid']['n_bars']} bars, NJS {s.meta['njs']}"
    if name == "page_inbox":
        import page as PG
        return PG.inbox()
    if name == "page_reply":
        import page as PG
        PG.reply(a["request"], a["text"], a.get("status"), a.get("session"))
        return f"replied to {a['request']}"
    if name == "session_list":
        return "\n".join(p.parent.name for p in sorted(SE.SESSIONS.glob("*/meta.json"))) or "(none)"
    s = SE.Session(a["session"])
    if name == "session_do":
        return SE.do(s, a["ops"].splitlines(), a.get("why", ""))
    if name == "session_view":
        return SE.view(s, a["bars"], int(a.get("sub", 4)), not a.get("map_only", False))
    if name == "session_stats":
        return SE.stats(s)
    if name == "session_undo":
        return SE.undo(s)
    if name == "session_history":
        return SE.history(s, int(a.get("last", 20)))
    if name == "session_plan":
        return SE.plan(s, a.get("set"), a.get("add"))
    if name == "session_preview":
        return SE.preview(s, int(a.get("bar", 1)))
    if name == "session_export":
        return SE.export(s, bool(a.get("install", False)))
    raise KeyError(name)


def handle(msg: dict) -> dict | None:
    mid, method = msg.get("id"), msg.get("method", "")
    if mid is None:                     # a notification
        return None
    if method == "initialize":
        ver = (msg.get("params") or {}).get("protocolVersion") or PROTOCOL
        res = {"protocolVersion": ver, "capabilities": {"tools": {"listChanged": False}},
               "serverInfo": {"name": "beatsaber-map-toolkit", "version": "0.2"},
               "instructions": "Map a Beat Saber song by hand: read it (song_overview, song_bars), write a plan "
                               "(session_plan), build it segment by segment (session_do with a why), look "
                               "(session_view, session_stats, session_preview), export."}
    elif method == "ping":
        res = {}
    elif method == "tools/list":
        res = {"tools": [{"name": n, **t} for n, t in TOOLS.items()]}
    elif method == "tools/call":
        p = msg.get("params") or {}
        err = io.StringIO()
        try:
            with contextlib.redirect_stdout(sys.stderr):
                text = call(p.get("name", ""), p.get("arguments") or {})
            res = {"content": [{"type": "text", "text": text}], "isError": False}
        except KeyError as e:
            res = {"content": [{"type": "text", "text": f"missing argument or unknown tool: {e}"}], "isError": True}
        except Exception as e:  # noqa: BLE001
            traceback.print_exc(file=err)
            sys.stderr.write(err.getvalue())
            res = {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}], "isError": True}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"no method {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": res}


def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            OUT.write(json.dumps({"jsonrpc": "2.0", "id": None,
                                  "error": {"code": -32700, "message": "parse error"}}) + "\n")
            OUT.flush()
            continue
        out = handle(msg)
        if out is not None:
            OUT.write(json.dumps(out, ensure_ascii=False) + "\n")
            OUT.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
