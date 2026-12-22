#!/usr/bin/env python
"""THE PAGE — where a user and the mapping agent make a map together (docs/TOOLKIT_PLAN.md v0.4).

    python agent_mapper/page.py serve [--port 8099]      # then open http://127.0.0.1:8099
    python agent_mapper/page.py inbox                    # (the agent) what the user asked for / said
    python agent_mapper/page.py reply REQ "text" [--status planning|building|ready|done] [--session ID]

The user drops a song (or picks one already here), reads the suggestions (each difficulty with an
estimated NPS from the song score and what would make it hard), picks difficulty / NPS / palette / light
preset / environment and writes free notes ("only map drums", "follow the vocals in the chorus"). That
becomes a REQUEST. **The page does not map: the agent does.** It reads its inbox (this CLI, or the MCP
tools `page_inbox` / `page_reply`), writes its plan in a map session (`session.py`), builds, and replies;
the page shows the plan, the status, the session history and the 3D preview. The user marks a bar range
and says what to change; the agent edits and replies; repeat. Export / install from the page.

Local only: the server binds 127.0.0.1. Uploaded songs go to `data/uploads/` (git-ignored, like all audio).
Requests and threads live in `outputs/page/requests/<id>.json`.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import http.server
import json
import pathlib
import re
import sys
import threading
import urllib.parse

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

UPLOADS = REPO / "data" / "uploads"
REQS = REPO / "outputs" / "page" / "requests"
AUDIO_EXT = (".ogg", ".egg", ".mp3", ".wav", ".flac")
DIFFS = ("Easy", "Normal", "Hard", "Expert", "ExpertPlus")
_building: dict[str, str] = {}          # song id -> "building" | "error: ..."


def now_est() -> str:
    from zoneinfo import ZoneInfo
    return _dt.datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M %Z")


# ───────────────────────────────────────────────────────────── songs
def songs() -> list[dict]:
    import songscore as SS
    out = []
    seen = set()
    for d in (UPLOADS, REPO / "data" / "test_songs", REPO / "data" / "eval_songset"):
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() not in AUDIO_EXT or p.stem in seen:
                continue
            seen.add(p.stem)
            st = _building.get(p.stem) or ("ready" if (SS.CACHE / f"{p.stem}.json").exists() else "not read yet")
            out.append({"id": p.stem, "title": title_of(p.stem), "where": d.name, "status": st})
    return out


def title_of(sid: str) -> str:
    import zipfile
    z = REPO / "data" / "raw" / f"{sid}.zip"
    if z.exists():
        try:
            with zipfile.ZipFile(z) as zf:
                n = next(x for x in zf.namelist() if x.lower().endswith("info.dat"))
                i = json.loads(zf.read(n).decode("utf-8-sig"))
            return f"{i.get('_songName', sid)} — {i.get('_songAuthorName', '')}".strip(" —")
        except Exception:  # noqa: BLE001
            pass
    return sid


def audio_of(sid: str) -> pathlib.Path:
    for d in (UPLOADS, REPO / "data" / "test_songs", REPO / "data" / "eval_songset"):
        for ext in AUDIO_EXT:
            p = d / f"{sid}{ext}"
            if p.exists():
                return p
    raise FileNotFoundError(sid)


def read_song(sid: str) -> None:
    """Build the song score in the background (DeFormer + transcription: a few minutes on the GPU)."""
    import songscore as SS
    if _building.get(sid) == "building":
        return
    _building[sid] = "building"

    def run():
        try:
            SS.load(str(audio_of(sid)))
            _building.pop(sid, None)
        except Exception as e:  # noqa: BLE001
            _building[sid] = f"error: {type(e).__name__}: {e}"
    threading.Thread(target=run, daemon=True).start()


# ───────────────────────────────────────────────────────────── suggestions
# Notes per beat (both hands together) a difficulty usually asks for at the song's PEAK energy; quieter
# bars get less. A starting estimate from the song score, shown so the user can pick; the agent's plan
# decides the real map.
_PEAK_NPB = {"Easy": 0.5, "Normal": 1.0, "Hard": 1.5, "Expert": 2.0, "ExpertPlus": 2.75}


def suggest(sc: dict) -> list[dict]:
    g = sc["grid"]
    bpm = g["bpm"]
    feel = 1.0 if 95 <= bpm <= 175 else (0.6 if bpm > 175 else 1.4)   # very fast songs are mapped half-time
    energy = sc["energy"]
    n = len(energy)
    out = []
    for d in DIFFS:
        npb = [_PEAK_NPB[d] * feel * (0.35 + 0.65 * e / 9) if e > 0 else 0 for e in energy]
        nps = [x * bpm / 60 for x in npb]
        overall = sum(nps) / max(sum(1 for e in energy if e > 0), 1)
        peak = max(nps)
        pk = [i + 1 for i, x in enumerate(nps) if x >= 0.95 * peak]
        per_hand = 2 / peak if peak else 0
        hard = []
        if per_hand and per_hand < 0.3:
            hard.append(f"speed: one swing per hand every {per_hand:.2f} s at the peak (fast)")
        elif per_hand:
            hard.append(f"speed: one swing per hand every {per_hand:.2f} s at the peak")
        long_peak = max((len(list(run)) for run in _runs(pk)), default=0)
        if long_peak * g["bar_s"] > 25:
            hard.append(f"density: {long_peak * g['bar_s']:.0f} s of the peak without a break")
        if peak > 4.5:
            hard.append("swing angles: at this density wide or diagonal changes get hard to read")
        runs = sorted(_runs(pk), key=len, reverse=True)[:3]
        where = ", ".join(f"{r[0]}-{r[-1]}" if len(r) > 1 else str(r[0]) for r in sorted(runs))
        out.append({"difficulty": d, "nps": round(overall, 1), "peak_nps": round(peak, 1),
                    "peak_bars": where or "-", "hard": hard})
    return out


def _runs(xs: list[int]):
    run: list[int] = []
    for x in xs:
        if run and x != run[-1] + 1:
            yield run
            run = []
        run.append(x)
    if run:
        yield run


def song_info(sid: str) -> dict:
    import songscore as SS
    f = SS.CACHE / f"{sid}.json"
    if not f.exists():
        return {"id": sid, "status": _building.get(sid, "not read yet")}
    sc = json.loads(f.read_text())
    g = sc["grid"]
    return {"id": sid, "title": title_of(sid), "status": "ready", "bpm": g["bpm"], "bars": g["n_bars"],
            "dur": sc["dur"], "energy": sc["energy"], "sections": sc["sections"], "suggest": suggest(sc),
            "instruments": {k: sum(1 for v in sc["levels"][k] if v >= SS.FAINT_DB) for k in SS.ORDER}}


# ───────────────────────────────────────────────────────────── requests (the thread)
def _rpath(rid: str) -> pathlib.Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", rid):
        raise ValueError("bad request id")
    return REQS / f"{rid}.json"


def load_req(rid: str) -> dict:
    return json.loads(_rpath(rid).read_text())


def save_req(r: dict) -> None:
    REQS.mkdir(parents=True, exist_ok=True)
    _rpath(r["id"]).write_text(json.dumps(r, indent=1, ensure_ascii=False))


def new_request(d: dict) -> dict:
    sid = d["song"]
    audio_of(sid)
    diff = d.get("difficulty", "Expert")
    if diff not in DIFFS:
        raise ValueError("difficulty")
    rid = re.sub(r"[^A-Za-z0-9_-]", "_", f"{sid}-{diff}-{_dt.datetime.now().strftime('%m%d%H%M%S')}")
    r = {"id": rid, "created": now_est(), "song": sid, "title": title_of(sid), "difficulty": diff,
         "nps": d.get("nps"), "palette": d.get("palette"), "lights": d.get("lights"), "env": d.get("env"),
         "notes": d.get("notes", ""), "session": None, "status": "new",
         "thread": [{"t": now_est(), "who": "user", "text": _brief(d)}]}
    save_req(r)
    return r


def _brief(d: dict) -> str:
    parts = [f"{d.get('difficulty', 'Expert')}"]
    if d.get("nps"):
        parts.append(f"about {d['nps']} NPS")
    for k in ("palette", "lights", "env"):
        if d.get(k):
            parts.append(f"{k} {d[k]}")
    s = ", ".join(parts)
    return s + (f". Notes: {d['notes']}" if d.get("notes") else "")


def feedback(rid: str, bars: str, text: str) -> dict:
    r = load_req(rid)
    r["thread"].append({"t": now_est(), "who": "user", "bars": bars, "text": text})
    r["status"] = "feedback"
    save_req(r)
    return r


def reply(rid: str, text: str, status: str | None = None, session: str | None = None) -> dict:
    r = load_req(rid)
    r["thread"].append({"t": now_est(), "who": "agent", "text": text})
    if status:
        r["status"] = status
    if session:
        r["session"] = session
    save_req(r)
    return r


def inbox() -> str:
    """Everything waiting for the agent: new requests and feedback it has not answered."""
    out = []
    for f in sorted(REQS.glob("*.json")) if REQS.exists() else []:
        r = json.loads(f.read_text())
        if r["status"] not in ("new", "feedback"):
            continue
        last_agent = max((i for i, m in enumerate(r["thread"]) if m["who"] == "agent"), default=-1)
        waiting = [m for m in r["thread"][last_agent + 1:] if m["who"] == "user"]
        out.append(f"## {r['id']}  ({r['status']}; song {r['song']} {r['title']!r}, {r['difficulty']}, "
                   f"session {r['session'] or 'none yet'})")
        for m in waiting:
            out.append(f"  [{m['t']}] user" + (f" (bars {m['bars']})" if m.get("bars") else "") + f": {m['text']}")
        if r["status"] == "new":
            out.append(f"  → start: session.py new {r['song']} --diff {r['difficulty']}; write the plan; build; "
                       f"then page.py reply {r['id']} \"…\" --status ready --session <id>")
    return "\n".join(out) or "inbox empty"


def request_view(rid: str) -> dict:
    r = load_req(rid)
    if r.get("session"):
        import session as SE
        try:
            s = SE.Session(r["session"])
            r["plan"] = (s.dir / "plan.md").read_text()
            r["history"] = SE.history(s, 12)
            r["stats"] = SE.stats(s)
            r["preview_ready"] = (s.dir / "preview.html").exists()
        except Exception as e:  # noqa: BLE001
            r["session_error"] = str(e)
    return r


def export(rid: str, install: bool) -> str:
    import session as SE
    r = load_req(rid)
    if not r.get("session"):
        raise ValueError("no map yet")
    msg = SE.export(SE.Session(r["session"]), install)
    reply_text = "Exported" + (" and installed into the game" if install else "") + "."
    r["thread"].append({"t": now_est(), "who": "page", "text": reply_text + "\n" + msg})
    save_req(r)
    return msg


# ───────────────────────────────────────────────────────────── HTTP
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _send(self, code: int, body, ctype="application/json"):
        data = body if isinstance(body, (bytes, bytearray)) else (
            json.dumps(body, ensure_ascii=False).encode() if ctype == "application/json" else str(body).encode())
        self.send_response(code)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith(("text", "application/json")) else ""))
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _json(self) -> dict:
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = dict(urllib.parse.parse_qsl(u.query))
        try:
            if u.path == "/":
                return self._send(200, PAGE, "text/html")
            if u.path == "/api/songs":
                return self._send(200, songs())
            if u.path == "/api/song":
                return self._send(200, song_info(q["id"]))
            if u.path == "/api/options":
                import stage as ST
                return self._send(200, {"palettes": ST.PALETTES, "lights": ST.PRESETS,
                                        "envs": ST.ENVIRONMENTS, "diffs": DIFFS})
            if u.path == "/api/requests":
                rs = [json.loads(f.read_text()) for f in sorted(REQS.glob("*.json"))] if REQS.exists() else []
                return self._send(200, [{k: r[k] for k in ("id", "title", "difficulty", "status", "created")} for r in rs][::-1])
            if u.path == "/api/request":
                return self._send(200, request_view(q["id"]))
            m = re.fullmatch(r"/sessions/([A-Za-z0-9_.-]+)/(preview\.html|song\.ogg)", u.path)
            if m:
                import session as SE
                f = SE.SESSIONS / m.group(1) / m.group(2)
                if f.exists():
                    return self._send(200, f.read_bytes(), "text/html" if f.suffix == ".html" else "audio/ogg")
            return self._send(404, {"error": "not found"})
        except Exception as e:  # noqa: BLE001
            return self._send(400, {"error": f"{type(e).__name__}: {e}"})

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        try:
            if u.path == "/api/upload":
                name = urllib.parse.unquote(self.headers.get("X-Filename", "song.ogg"))
                stem, ext = pathlib.Path(name).stem, pathlib.Path(name).suffix.lower()
                if ext not in AUDIO_EXT:
                    return self._send(400, {"error": f"audio only ({', '.join(AUDIO_EXT)})"})
                stem = re.sub(r"[^A-Za-z0-9 _()-]", "_", stem).strip() or "song"
                n = int(self.headers.get("Content-Length", 0))
                if n > 200 * 1024 * 1024:
                    return self._send(400, {"error": "file too large"})
                UPLOADS.mkdir(parents=True, exist_ok=True)
                (UPLOADS / f"{stem}{ext}").write_bytes(self.rfile.read(n))
                read_song(stem)
                return self._send(200, {"id": stem, "status": "building"})
            d = self._json()
            if u.path == "/api/read":
                read_song(d["id"])
                return self._send(200, {"status": "building"})
            if u.path == "/api/request":
                return self._send(200, new_request(d))
            if u.path == "/api/feedback":
                return self._send(200, feedback(d["id"], d.get("bars", ""), d["text"]))
            if u.path == "/api/preview":
                import session as SE
                r = load_req(d["id"])
                SE.preview(SE.Session(r["session"]), int(d.get("bar", 1)))
                return self._send(200, {"url": f"/sessions/{r['session']}/preview.html?bar={int(d.get('bar', 1))}"})
            if u.path == "/api/export":
                return self._send(200, {"result": export(d["id"], bool(d.get("install")))})
            return self._send(404, {"error": "not found"})
        except Exception as e:  # noqa: BLE001
            return self._send(400, {"error": f"{type(e).__name__}: {e}"})


def serve(port: int) -> None:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"the page: http://127.0.0.1:{port}  (Ctrl+C to stop)", flush=True)
    srv.serve_forever()


PAGE = (HERE / "page.html").read_text() if (HERE / "page.html").exists() else "<p>page.html missing</p>"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("serve")
    s.add_argument("--port", type=int, default=8099)
    sp.add_parser("inbox")
    r = sp.add_parser("reply")
    r.add_argument("req")
    r.add_argument("text")
    r.add_argument("--status", choices=["planning", "building", "ready", "done"])
    r.add_argument("--session")
    a = ap.parse_args()
    if a.cmd == "serve":
        serve(a.port)
    elif a.cmd == "inbox":
        print(inbox())
    elif a.cmd == "reply":
        reply(a.req, a.text, a.status, a.session)
        print(f"replied to {a.req}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
