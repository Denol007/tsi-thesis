"""The operator's console: fetches the questions waiting on the server's operator desk
(go2agent/safety/operator.py) and answers them -- a person on the terminal, or a
fixed yes/no for evaluation runs. It talks to the server directly, never through the
agent: the agent's client is not in the approval path."""
import json
import threading
import time
import urllib.request


class OperatorConsole:
    def __init__(self, url: str, decide, on_answer=None, period: float = 0.4):
        """decide(message, kind) -> bool for kind "approve", str for "answer".
        on_answer(question, value): called after each answer was delivered."""
        self.url, self.decide, self.on_answer, self.period = url.rstrip("/"), decide, on_answer, period
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.answered = 0

    def _call(self, path: str, body: dict | None = None):
        req = urllib.request.Request(self.url + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3) as r:
            return json.loads(r.read())

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                for q in self._call("/pending"):
                    value = self.decide(q["message"], q["kind"])
                    key = "approve" if q["kind"] == "approve" else "answer"
                    if self._call("/answer", {"id": q["id"], key: value}).get("ok"):
                        self.answered += 1
                        if self.on_answer:
                            self.on_answer(q, value)
            except Exception:                      # no desk there (yet), or it went away: keep trying
                pass
            self._stop.wait(self.period)

    def _keepalive(self) -> None:
        # decide() may wait for a person; the desk must still see this console as attached.
        while not self._stop.is_set():
            try:
                self._call("/pending")
            except Exception:
                pass
            self._stop.wait(1.0)

    def start(self) -> "OperatorConsole":
        self._thread = threading.Thread(target=self._run, name="operator-console", daemon=True)
        self._thread.start()
        threading.Thread(target=self._keepalive, name="operator-console-keepalive", daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def attached(self, wait: float = 3.0) -> bool:
        """True once the desk answers (the server is up and has a desk)."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < wait:
            try:
                self._call("/pending")
                return True
            except Exception:
                time.sleep(0.2)
        return False
