"""Audit journal: one JSON line per tool call, whatever its outcome.

The raw material for the mission grader and the failure-mode analysis
(J20/J21 in the Jev map): what was asked, what L2 decided and why, what the
robot did, how long it took. Written as each call ends, so a crash loses at
most the call in flight.
"""
import json
import threading
import time
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import anyio


class Journal:
    def __init__(self, path: str | Path | None = None, keep: int = 200):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._recent: deque[dict] = deque(maxlen=keep)
        self._lock = threading.Lock()
        self._seq = 0

    @contextmanager
    def call(self, tool: str, args: dict, pose: dict | None = None):
        """Wrap one tool call. The body fills rec["decision"], rec["checks"],
        rec["result"]; the outcome and the timing are filled in here."""
        with self._lock:
            self._seq += 1
            seq = self._seq
        rec = {"seq": seq, "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
               "tool": tool, "args": args, "pose_before": pose}
        t0 = time.perf_counter()
        try:
            yield rec
            rec.setdefault("outcome", "ok")
        except BaseException as e:
            if _cancelled(e):
                rec["outcome"] = "cancelled"
            else:
                rec["outcome"] = "error"
                rec["error"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            rec["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            self._write(rec)

    def _write(self, rec: dict) -> None:
        line = json.dumps(rec, default=str)
        with self._lock:
            self._recent.append(rec)
            if self.path:
                with self.path.open("a") as f:
                    f.write(line + "\n")

    def recent(self, n: int = 50) -> list[dict]:
        with self._lock:
            return list(self._recent)[-n:]


def _cancelled(e: BaseException) -> bool:
    try:
        return isinstance(e, anyio.get_cancelled_exc_class())
    except Exception:            # not inside an async backend
        return False
