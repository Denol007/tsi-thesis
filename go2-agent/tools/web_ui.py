#!/usr/bin/env python3
"""The operator's page: chat with the agent, the robot's eyes, approvals, status, STOP,
voice in and out -- in a browser instead of the terminal.

  # the robot (scripts/robot-server.sh running in another terminal):
  scripts/run-tool.sh tools/web_ui.py --server http://127.0.0.1:8765/mcp \\
      --operator-url http://127.0.0.1:8766 --explore --model sonnet
  # the simulator (starts its own go2-mcp over stdio, like tools/chat.py):
  scripts/run-tool.sh tools/web_ui.py --config config/sim.yaml --sim --explore --model haiku

Then open http://127.0.0.1:8080 . Bound to 127.0.0.1 only.

What goes where:
- chat: one AgentSession (go2agent/l3/agent.py); its events are streamed to the page;
- approvals: this process is the operator's console on the server's operator desk
  (go2agent/safety/operator.py). The agent's client is not in that path, and the
  terminal is never asked;
- STOP: with --server, a second plain MCP connection calls the `stop` tool directly,
  not through the agent. Without --server (stdio) there is no second connection:
  STOP interrupts the agent, and the server answers a cancelled motion with StopMove;
- voice: the browser's speech recognition and synthesis (Chrome, Edge, Safari);
  speak() below is where a robot-speaker backend plugs in.
"""
import argparse
import asyncio
import json
import math
import os
import signal
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import chat as chat_tool  # noqa: E402  (explore_config, start_viewer, follow_robot, LIVE)
from go2agent.l3.agent import MODELS, AgentSession, Operator  # noqa: E402
from go2agent.live import clear  # noqa: E402

PAGE = ROOT / "tools" / "web_ui" / "index.html"
LIVE = chat_tool.LIVE


ROBOT_VOICE = {"on": False, "voice": "Milena", "voice_en": "Daniel", "robot": "root@192.168.88.55"}


def speak(text: str) -> None:
    """The agent's final words of a turn. With --robot-voice they come out of the Go2's own
    speaker (tools/robot_say.py: the laptop makes the speech, the robot's megaphone plays
    it); otherwise the page speaks them in the browser."""
    if not ROBOT_VOICE["on"]:
        return
    import re
    plain = re.sub(r"[*_`#>|]+", "", text)                    # no markdown read aloud
    plain = re.sub(r"\s+", " ", plain).strip()[:600]
    if not plain:
        return
    # One phrase at a time, in order: what the agent says while it works ("вижу дверь, иду
    # к ней") and its last words. If it talks faster than the speaker, older phrases that
    # have not started yet are dropped so the voice never lags far behind the robot.
    while _VOICE_Q.qsize() >= 2:
        try:
            _VOICE_Q.get_nowait()
        except Exception:
            break
    _VOICE_Q.put(plain)
    global _VOICE_T
    if _VOICE_T is None:
        import threading
        _VOICE_T = threading.Thread(target=_voice_loop, name="robot-voice", daemon=True)
        _VOICE_T.start()


import queue as _queue
_VOICE_Q: "_queue.Queue[str]" = _queue.Queue()
_VOICE_T = None


def _voice_loop() -> None:
    import robot_say
    while True:
        text = _VOICE_Q.get()
        try:
            # tools/robot_ears.py does not listen while the robot talks: about 14 letters a second
            (ROOT / "runs" / "voice-speaking").write_text(str(time.time() + len(text) / 14 + 2.5))
            # a Russian voice reads English with an accent: the voice follows the language
            russian = sum("а" <= c.lower() <= "я" or c in "ёЁ" for c in text) > len(text) * 0.2
            robot_say.say(text, voice=ROBOT_VOICE["voice"] if russian else ROBOT_VOICE["voice_en"],
                          robot=ROBOT_VOICE["robot"])
        except Exception as e:
            print(f"[voice] {type(e).__name__}: {e}", flush=True)


CELL = 0.05            # m: the accumulated map's cell
MAX_CELLS = 80000      # the oldest cells go when the map grows past this


class MapLayer:
    """The map on the page: the live LiDAR scan, and every obstacle cell seen so far
    (5 cm cells with a hit count), so the picture builds up as the robot walks and
    survives a page reload. Fed from the server's robot://scan, robot://map and
    robot://memory resources."""

    def __init__(self):
        self.lock = threading.Lock()
        self.cells: dict[tuple[int, int], list] = {}       # (i, j) -> [hits, last seen, height]
        self.scan: dict | None = None
        self.scan_t = 0.0
        self.scans = 0
        self.places: list = []
        self.trail: list = []
        self.objects: list = []
        self.note = "no LiDAR data"

    def feed_scan(self, scan: dict) -> None:
        now = time.time()
        with self.lock:
            self.scan, self.scan_t, self.note = scan, now, ""
            self.scans += 1
            for x, y, h in scan.get("points") or []:
                k = (int(math.floor(x / CELL)), int(math.floor(y / CELL)))
                c = self.cells.get(k)
                if c is None:
                    self.cells[k] = [1, now, h]
                else:
                    c[0] += 1
                    c[1] = now
                    c[2] = max(c[2], h)
            if len(self.cells) > MAX_CELLS:
                old = sorted(self.cells.items(), key=lambda kv: kv[1][1])[:len(self.cells) - MAX_CELLS + 2000]
                for k, _ in old:
                    del self.cells[k]

    def to_json(self, since: float) -> dict:
        """Cells seen after `since` (0 = all of them), the live scan and the overlays."""
        with self.lock:
            now = time.time()
            cells = [[k[0], k[1], c[0], round(c[2], 2)] for k, c in self.cells.items() if c[1] > since]
            scan = self.scan or {}
            return {"now": now, "cell": CELL, "cells": cells, "total_cells": len(self.cells),
                    "pose": scan.get("pose"), "points": scan.get("points") or [],
                    "scan_age_s": None if not self.scan else round(now - self.scan_t + (scan.get("age_s") or 0), 2),
                    "scans": self.scans, "places": self.places, "trail": self.trail,
                    "objects": self.objects, "note": self.note}


class State:
    """Everything the page shows, behind one lock."""

    def __init__(self):
        self.lock = threading.Lock()
        self.events: list[dict] = []
        self.busy = False
        self.pending: list[dict] = []          # operator desk questions, with "left_s"
        self.desk = "off"                      # off | waiting | attached
        self.status: dict | None = None
        self.path: dict | None = None
        self.status_note = ""
        self.info: dict = {}
        self.free: dict = {}                   # direction -> clear_m (None = nothing in the way)
        self.map = MapLayer()

    def add(self, kind: str, **data) -> None:
        with self.lock:
            self.events.append({"n": len(self.events), "ts": time.time(), "kind": kind, **data})


class Desk:
    """This process as the operator's console: keeps polling the server's desk (which
    keeps it attached) and posts the answers the page sends."""

    def __init__(self, url: str, state: State, timeout_s: float = 60.0):
        self.url, self.state, self.timeout_s = url.rstrip("/"), state, timeout_s
        self.seen: dict[str, dict] = {}

    def _call(self, path: str, body: dict | None = None):
        req = urllib.request.Request(self.url + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3) as r:
            return json.loads(r.read())

    def run(self) -> None:
        while True:
            try:
                qs = self._call("/pending")
                now = time.time()
                for q in qs:
                    q["left_s"] = max(0, round(self.timeout_s - (now - q["asked_at"])))
                    if q["id"] not in self.seen:
                        self.seen[q["id"]] = q
                        self.state.add("question", id=q["id"], qkind=q["kind"], message=q["message"])
                        speak(q["message"] + " Say yes or no.")      # asked aloud; tools/robot_ears.py hears the answer
                with self.state.lock:
                    self.state.pending, self.state.desk = qs, "attached"
            except Exception:
                with self.state.lock:
                    self.state.pending, self.state.desk = [], "waiting"
            time.sleep(0.5)

    def answer(self, qid: str, value) -> bool:
        q = self.seen.get(qid)
        if q is None:
            return False
        key = "approve" if q["kind"] == "approve" else "answer"
        ok = bool(self._call("/answer", {"id": qid, key: value}).get("ok"))
        self.state.add("answer", id=qid, qkind=q["kind"], value=value, ok=ok, message=q["message"])
        return ok


def with_operator_port(config: Path, port: int) -> Path:
    """A copy of the config whose server opens its operator desk on `port` (the stdio
    case: the server is ours to start). Relative paths are made absolute."""
    cfg = yaml.safe_load(config.read_text())
    base = config.resolve().parent
    for key in ("waypoints", "journal_dir", "live_dir"):
        if cfg.get(key):
            cfg[key] = str((base / cfg[key]).resolve())
    mem = cfg.get("memory") or {}
    if mem.get("path"):
        mem["path"] = str((base / mem["path"]).resolve())
    if (mem.get("visual") or {}).get("dir"):
        mem["visual"]["dir"] = str((base / mem["visual"]["dir"]).resolve())
    if (cfg.get("explore") or {}).get("places"):
        cfg["explore"]["places"] = str((base / cfg["explore"]["places"]).resolve())
    cfg["operator"] = {**(cfg.get("operator") or {}), "enabled": True, "port": port}
    d = ROOT / "runs" / "web-ui"
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"config-{os.getpid()}.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


class App:
    def __init__(self, a):
        self.a, self.state = a, State()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.session: AgentSession | None = None
        self.turn: asyncio.Future | None = None
        self.side = None                               # the second MCP connection (HTTP case)
        self.desk = Desk(a.operator_url, self.state) if a.operator_url else None

    # ------------------------------------------------------------------ agent
    def _log_hook(self, original):
        def log(kind: str, **data):
            original(kind, **data)
            if kind in ("say", "call", "result", "interrupt"):
                self.state.add(kind, **{k: v for k, v in data.items() if k != "raw"})
            if kind == "say" and data.get("text"):
                speak(data["text"])
        log.close = original.close
        return log

    async def run_turn(self, text: str) -> None:
        self.state.add("you", text=text)
        try:
            r = await self.session.ask(text)
            self.state.add("turn_end", tool_calls=r.tool_calls, duration_s=round(r.duration_s or 0, 1),
                           cost_usd=r.cost_usd, final_text=r.final_text, outcome=r.outcome,
                           interrupted=(r.terminal_reason or "").startswith("aborted"), errors=r.errors)
            # every "say" of the turn, the last one included, was spoken as it came (_log_hook)
        except Exception as e:
            self.state.add("error", text=f"{type(e).__name__}: {e}")
        finally:
            with self.state.lock:
                self.state.busy = False

    def say(self, text: str) -> tuple[bool, str]:
        with self.state.lock:
            if self.state.busy:
                return False, "the agent is still busy"
            self.state.busy = True
        self.turn = asyncio.run_coroutine_threadsafe(self.run_turn(text), self.loop)
        return True, ""

    def interrupt(self) -> None:
        asyncio.run_coroutine_threadsafe(self.session.interrupt(), self.loop)

    def stop(self) -> str:
        """STOP: straight to the server when there is a second connection, and the agent
        is interrupted either way."""
        how = "interrupt"
        if self.side is not None:
            fut = asyncio.run_coroutine_threadsafe(self.side.call_tool("stop", {}), self.loop)
            try:
                fut.result(5)
                how = "stop tool + interrupt"
            except Exception as e:
                how = f"interrupt (stop tool failed: {type(e).__name__})"
        with self.state.lock:
            busy = self.state.busy
        if busy:
            self.interrupt()
        self.state.add("stop", how=how)
        return how

    async def _resource(self, c, uri: str):
        r = await c.read_resource(uri)
        return json.loads(r.contents[0].text)

    async def watch_status(self) -> None:
        """The HTTP case: a plain MCP client of our own for status, the map and STOP.
        The scan is read twice a second; status, free space and the overlays every 2 s."""
        from mcp import Client
        m = self.state.map
        while True:
            try:
                async with Client(self.a.server, read_timeout_seconds=10) as c:
                    self.side = c
                    n = 0
                    while True:
                        if n % 4 == 0:
                            # Resources, not tools: a tool call is a journal record, and a
                            # screen polling every 2 s buried the agent's calls (4300 lines).
                            st = await self._resource(c, "robot://status")
                            fr = await self._resource(c, "robot://free")
                            free = {d: (v if fr.get("lidar_ok") else "?") for d, v in fr["clear_m"].items()}
                            fw = {"direction": "forward", "clear_m": fr["clear_m"]["forward"],
                                  "lidar_ok": fr.get("lidar_ok"), "fits": []}
                            with self.state.lock:
                                self.state.status, self.state.path, self.state.status_note = st, fw, ""
                                self.state.free = free
                            try:
                                world = await self._resource(c, "robot://map")
                                with m.lock:
                                    m.places, m.trail = world.get("places") or [], world.get("trail") or []
                            except Exception:
                                pass
                            try:
                                mem = await self._resource(c, "robot://memory")
                                with m.lock:
                                    m.objects = [{"what": s.get("what"), "x": s.get("x"), "y": s.get("y"),
                                                  "p": s.get("p")} for s in mem if s.get("x") is not None]
                            except Exception:
                                pass
                        try:
                            m.feed_scan(await self._resource(c, "robot://scan"))
                        except Exception as e:
                            # An older server has no robot://scan: the rest of the page still works.
                            with m.lock:
                                m.note = f"no LiDAR data (the server does not provide robot://scan: {type(e).__name__})"
                        n += 1
                        await asyncio.sleep(0.5)
            except Exception as e:
                self.side = None
                with self.state.lock:
                    self.state.status_note = f"no connection to the server ({type(e).__name__})"
                await asyncio.sleep(3.0)

    async def main(self) -> None:
        a = self.a
        self.loop = asyncio.get_running_loop()
        # The page is the only console: no terminal console inside the session, and the
        # elicitation hook (used only when no desk is attached) never reads stdin.
        self.session = AgentSession(a.model, a.config, Operator("no"), a.effort, a.max_turns, a.budget,
                                    chat=True, echo=None, explore=a.explore, server_url=a.server,
                                    operator_url=None)
        self.session.log = self._log_hook(self.session.log)
        self.state.info = {"robot_voice": ROBOT_VOICE["on"],
                           "model": MODELS.get(a.model, a.model), "effort": a.effort, "explore": a.explore,
                           "mode": "http" if a.server else "stdio", "run_dir": str(self.session.run_dir),
                           "desk": a.operator_url}
        if not a.server:
            self.state.status_note = ("server started by the agent (stdio): no separate connection, "
                                      "STOP interrupts the agent")
            self.state.map.note = "the map needs a separate connection (--server)"
        async with self.session:
            self.state.add("ready", **self.state.info)
            print(f"[web-ui] http://127.0.0.1:{a.port}  (model {self.state.info['model']}, "
                  f"{self.state.info['mode']}, log {self.session.run_dir})", flush=True)
            if a.server:
                asyncio.ensure_future(self.watch_status())
            await asyncio.Event().wait()


def handler(app: App):
    st = app.state

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False, default=str).encode())

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/state":
                after = int(parse_qs(u.query).get("after", ["-1"])[0])
                frames = [p.name for p in sorted(LIVE.glob("*.jpg"))[-5:]][::-1]
                with st.lock:
                    return self._json({"events": st.events[after + 1:], "busy": st.busy, "pending": st.pending,
                                       "desk": st.desk, "status": st.status, "path": st.path,
                                       "status_note": st.status_note, "frames": frames, "info": st.info,
                                       "free": st.free})
            if u.path == "/api/map":
                since = float(parse_qs(u.query).get("since", ["0"])[0])
                return self._json(st.map.to_json(since))
            if u.path.startswith("/live/"):
                name = Path(u.path).name
                f = LIVE / name
                if name.endswith(".jpg") and f.exists():
                    try:
                        return self._send(200, f.read_bytes(), "image/jpeg")
                    except OSError:
                        pass
                return self._json({"error": "no such frame"}, 404)
            self._json({"error": "no such path"}, 404)

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                return self._json({"error": "bad request"}, 400)
            if self.path == "/api/say":
                text = str(req.get("text", "")).strip()
                if not text:
                    return self._json({"ok": False, "error": "empty message"}, 400)
                if app.session is None or app.loop is None:
                    return self._json({"ok": False, "error": "the agent is still starting"}, 503)
                ok, why = app.say(text)
                return self._json({"ok": ok, "error": why}, 200 if ok else 409)
            if self.path == "/api/interrupt":
                app.interrupt()
                return self._json({"ok": True})
            if self.path == "/api/stop":
                return self._json({"ok": True, "how": app.stop()})
            if self.path == "/api/answer":
                if app.desk is None:
                    return self._json({"ok": False, "error": "no operator channel"}, 409)
                value = req["approve"] if "approve" in req else req.get("answer", "")
                try:
                    return self._json({"ok": app.desk.answer(str(req.get("id")), value)})
                except Exception as e:
                    return self._json({"ok": False, "error": f"{type(e).__name__}: {e}"}, 502)
            self._json({"error": "no such path"}, 404)

    return H


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--model", default="sonnet", help="sonnet | haiku | a full model id")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "robot.yaml")
    ap.add_argument("--server", help="a go2-mcp already running, e.g. http://127.0.0.1:8765/mcp "
                    "(scripts/robot-server.sh). Without it the server is started here over stdio")
    ap.add_argument("--operator-url", default="http://127.0.0.1:8766", help="the server's operator desk")
    ap.add_argument("--explore", action="store_true", help="no map, no place names, an empty memory")
    ap.add_argument("--sim", action="store_true", help="start the simulator window first")
    ap.add_argument("--robot", default="root@192.168.88.55", help="with --server: where the live pictures come from")
    ap.add_argument("--robot-key", type=Path, default=Path.home() / ".ssh" / "go2_robot")
    ap.add_argument("--no-follow", action="store_true", help="with --server: do not copy the live pictures from --robot")
    ap.add_argument("--live-dir", type=Path, help="where the server writes its live pictures (default runs/live)")
    ap.add_argument("--robot-voice", nargs="?", const="Milena", metavar="VOICE",
                    help="speak the agent's answers through the robot's speaker (a macOS voice name)")
    ap.add_argument("--max-turns", type=int, default=60)
    ap.add_argument("--budget", type=float, default=3.0, help="USD cap per request")
    a = ap.parse_args()
    if a.robot_voice:
        ROBOT_VOICE.update(on=True, voice=a.robot_voice, robot=a.robot)

    global LIVE
    if a.live_dir:
        LIVE = a.live_dir
    (ROOT / "runs").mkdir(exist_ok=True)
    LIVE.mkdir(parents=True, exist_ok=True)
    clear(LIVE)
    if not a.server:
        if a.explore:
            a.config = chat_tool.explore_config(a.config)
        if a.operator_url:                              # our own server: put its desk where we listen
            a.config = with_operator_port(a.config, urlparse(a.operator_url).port or 8766)
    sim = chat_tool.start_viewer(ROOT / "runs" / "chat-sim.log") if a.sim else None
    if a.server and not a.no_follow:
        chat_tool.follow_robot(a.robot, a.robot_key)

    app = App(a)
    if app.desk:
        threading.Thread(target=app.desk.run, name="desk", daemon=True).start()
    httpd = ThreadingHTTPServer(("127.0.0.1", a.port), handler(app))
    threading.Thread(target=httpd.serve_forever, name="web-ui", daemon=True).start()
    try:
        asyncio.run(app.main())
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        if sim:
            os.killpg(sim.pid, signal.SIGTERM)
        print("bye")


if __name__ == "__main__":
    main()
