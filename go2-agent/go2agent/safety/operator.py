"""The operator's desk: the person's yes or no, on a channel of its own.

When the safety check wants a person's approval (or the agent asks a question),
the usual way is MCP elicitation: the question travels through the agent's own
client. On the robot (2026-11-12) that client turned 12 of 17 "yes" answers into
"cancel" before they reached the server. So the question can also wait here, on
the server, and an operator console (tools/chat.py, go2agent/l3/console.py)
fetches and answers it over a small HTTP port bound to 127.0.0.1 -- reached
through the SSH tunnel when the server runs on the robot. The agent has no tool
or resource that leads here: it cannot approve its own calls.

  GET  /pending          -> [{"id", "kind": "approve"|"answer", "message", "asked_at"}]
  POST /answer {"id", "approve": bool}  or  {"id", "answer": str}   -> {"ok": bool}

A console counts as attached while it keeps polling (ATTACH_S); without one the
server falls back to MCP elicitation. A question nobody answers in `timeout_s`
is a no.
"""
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ATTACH_S = 5.0


class OperatorDesk:
    def __init__(self, timeout_s: float = 60.0, attach_s: float = ATTACH_S):
        self.timeout_s, self.attach_s = timeout_s, attach_s
        self._lock = threading.Lock()
        self._q: dict[str, dict] = {}
        self._last_poll = -1e9
        self._http = None

    # ------------------------------------------------------------ the server's side
    def attached(self) -> bool:
        return time.monotonic() - self._last_poll < self.attach_s

    def post(self, kind: str, message: str) -> str:
        """Put a question on the desk; -> its id."""
        qid = uuid.uuid4().hex[:10]
        with self._lock:
            self._q[qid] = {"id": qid, "kind": kind, "message": message, "asked_at": time.time(),
                            "event": threading.Event(), "value": None}
        return qid

    def wait(self, qid: str, timeout_s: float | None = None) -> tuple[str, object]:
        """Block until the question is answered. -> ("answered", value) or ("timeout", None)."""
        e = self._q.get(qid)
        if e is None:
            return "timeout", None
        ok = e["event"].wait(self.timeout_s if timeout_s is None else timeout_s)
        self.withdraw(qid)
        return ("answered", e["value"]) if ok else ("timeout", None)

    def ask(self, kind: str, message: str, timeout_s: float | None = None) -> tuple[str, object]:
        return self.wait(self.post(kind, message), timeout_s)

    def withdraw(self, qid: str) -> None:
        with self._lock:
            self._q.pop(qid, None)

    # ----------------------------------------------------------- the console's side
    def pending(self) -> list[dict]:
        """What waits for an answer. Calling it is what keeps a console attached."""
        self._last_poll = time.monotonic()
        with self._lock:
            return [{k: e[k] for k in ("id", "kind", "message", "asked_at")}
                    for e in self._q.values() if not e["event"].is_set()]

    def answer(self, qid: str, value) -> bool:
        with self._lock:
            e = self._q.get(qid)
            if e is None or e["event"].is_set():
                return False
            e["value"] = bool(value) if e["kind"] == "approve" else str(value)
            e["event"].set()
            return True

    # ------------------------------------------------------------------------ http
    def serve(self, port: int = 8766, host: str = "127.0.0.1") -> int:
        """Start the HTTP side in a thread; -> the port (0 picks a free one)."""
        desk = self

        class H(BaseHTTPRequestHandler):
            def _json(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/pending":
                    return self._json(200, desk.pending())
                self._json(404, {"error": "no such path"})

            def do_POST(self):
                if self.path != "/answer":
                    return self._json(404, {"error": "no such path"})
                try:
                    req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                    value = req["approve"] if "approve" in req else req["answer"]
                    self._json(200, {"ok": desk.answer(req["id"], value)})
                except Exception as e:
                    self._json(400, {"error": f"{type(e).__name__}: {e}"})

        self._http = ThreadingHTTPServer((host, port), H)
        threading.Thread(target=self._http.serve_forever, name="operator-desk", daemon=True).start()
        return self._http.server_address[1]

    def close(self) -> None:
        if self._http:
            self._http.shutdown()
            self._http.server_close()


def start(cfg: dict | None) -> OperatorDesk | None:
    """The desk from a config's `operator` section ({enabled, port, timeout_s}); on by
    default. None when it is switched off or the port is taken (then: MCP elicitation)."""
    cfg = cfg or {}
    if not cfg.get("enabled", True):
        return None
    desk = OperatorDesk(timeout_s=float(cfg.get("timeout_s", 60.0)))
    try:
        desk.serve(int(cfg.get("port", 8766)))
    except OSError as e:
        print(f"[go2-mcp] operator desk off ({e}); approvals go through MCP elicitation", file=sys.stderr, flush=True)
        return None
    return desk
