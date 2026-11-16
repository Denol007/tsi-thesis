"""The visual memory, kept on the laptop (tools/visual_service.py), as the server
on the robot sees it: the same offer() and search() as VisualMemory.

Frames go over in a background thread, so a photo never waits for the network;
when the laptop is gone the frames are dropped and counted, and search returns
nothing -- recall_object then answers from the sightings alone.
"""
import base64
import json
import queue
import threading
import urllib.request

import numpy as np

from .visual import SAME_VIEW, StoredFrame


class RemoteVisualMemory:
    def __init__(self, url: str = "http://127.0.0.1:6334", timeout: float = 10.0):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self._q: queue.Queue = queue.Queue(maxsize=64)
        self._last: tuple[float, float, float] | None = None
        self.indexed = 0
        self.dropped = 0
        threading.Thread(target=self._run, name="visual-remote", daemon=True).start()

    def _post(self, path: str, obj, timeout: float | None = None):
        req = urllib.request.Request(self.url + path, data=json.dumps(obj).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
            return json.loads(r.read())

    def offer(self, frame, room: str | None, mission: str | None, obstacles: np.ndarray) -> bool:
        if self._last is not None:
            x, y, yaw = self._last
            dyaw = abs((frame.yaw_deg - yaw + 180) % 360 - 180)
            if np.hypot(frame.x - x, frame.y - y) < SAME_VIEW[0] and dyaw < SAME_VIEW[1]:
                return False
        self._last = (frame.x, frame.y, frame.yaw_deg)
        try:
            self._q.put_nowait((frame, room, mission, np.asarray(obstacles, dtype=np.float32)))
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def _run(self) -> None:
        while True:
            frame, room, mission, obs = self._q.get()
            try:
                self._post("/offer", {
                    "frame": {"id": frame.id, "jpeg": base64.b64encode(frame.jpeg).decode(), "x": frame.x,
                              "y": frame.y, "yaw_deg": frame.yaw_deg, "body_height": frame.body_height,
                              "t": frame.t},
                    "room": room, "mission": mission, "obstacles": obs.round(3).tolist()})
                self.indexed += 1
            except Exception as e:                       # the laptop is away: never stop the robot
                self.dropped += 1
                print(f"[visual-remote] {frame.id} not sent: {e!r}", flush=True)
            finally:
                self._q.task_done()

    def flush(self, timeout: float = 30.0) -> None:
        import time
        t0 = time.monotonic()
        while self._q.unfinished_tasks and time.monotonic() - t0 < timeout:
            time.sleep(0.05)

    def search(self, text: str, k: int = 8) -> list[StoredFrame]:
        try:
            hits = self._post("/search", {"text": text, "k": k}, timeout=30.0)
        except Exception as e:
            print(f"[visual-remote] search failed: {e!r}", flush=True)
            return []
        return [StoredFrame(h["id"], base64.b64decode(h["jpeg"]), h["x"], h["y"], h["yaw_deg"],
                            h["body_height"], h["t"], h.get("room"), h.get("mission"),
                            np.asarray(h["obstacles"], dtype=np.float32).reshape(-1, 3), h["score"])
                for h in hits]

    def count(self) -> int:
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
                return json.loads(r.read())["count"]
        except Exception:
            return 0
