#!/usr/bin/env python3
"""The visual memory on the laptop, for a go2-mcp running on the robot.

The robot's CPU is busy keeping the robot upright and has no room for CLIP, so
the embeddings and Qdrant stay here; the robot reaches this service through
the SSH tunnel scripts/robot-server.sh opens (-R 6334 -> here). Same memory as
in the simulator (go2agent/memory/visual.py), over HTTP:

  POST /offer   {"frame": {id, jpeg (base64), x, y, yaw_deg, body_height, t},
                 "room", "mission", "obstacles": [[x, y, h], ...]}   -> {"queued"}
  POST /search  {"text", "k"}   -> [{frame fields, jpeg, room, mission, obstacles, score}]
  GET  /health  -> {"count", "indexed", "dropped", "collection"}

  scripts/run-tool.sh tools/visual_service.py --collection explore_20261112 --dir runs/visual/x
Listens on 127.0.0.1 only.
"""
import argparse
import base64
import json
import sys
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from go2agent.memory.visual import ClipEmbedder, VisualMemory  # noqa: E402


@dataclass
class _Frame:
    id: str
    jpeg: bytes
    x: float
    y: float
    yaw_deg: float
    body_height: float
    t: float


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=6334)
    ap.add_argument("--collection", default="go2_robot_frames")
    ap.add_argument("--dir", type=Path, default=ROOT / "runs" / "visual" / "robot")
    ap.add_argument("--qdrant", default="http://localhost:6333")
    a = ap.parse_args()
    print(f"[visual] loading CLIP; collection {a.collection}, frames in {a.dir}", flush=True)
    vm = VisualMemory(a.dir, ClipEmbedder(), url=a.qdrant, collection=a.collection)

    class H(BaseHTTPRequestHandler):
        def _json(self, code: int, obj) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):          # quiet: one line per frame would drown the terminal
            pass

        def do_GET(self):
            if self.path == "/health":
                return self._json(200, {"count": vm.count(), "indexed": vm.indexed, "dropped": vm.dropped,
                                        "collection": a.collection})
            self._json(404, {"error": "no such path"})

        def do_POST(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if self.path == "/offer":
                    f = req["frame"]
                    fr = _Frame(f["id"], base64.b64decode(f["jpeg"]), f["x"], f["y"], f["yaw_deg"],
                                f["body_height"], f["t"])
                    obs = np.asarray(req.get("obstacles") or [], dtype=np.float32).reshape(-1, 3)
                    q = vm.offer(fr, req.get("room"), req.get("mission"), obs)
                    if q:
                        print(f"[visual] + {fr.id} at ({fr.x:.2f}, {fr.y:.2f}) {fr.yaw_deg:.0f}°", flush=True)
                    return self._json(200, {"queued": q})
                if self.path == "/search":
                    hits = vm.search(req["text"], int(req.get("k", 8)))
                    print(f"[visual] ? {req['text']!r}: {len(hits)} frames", flush=True)
                    return self._json(200, [{
                        "id": h.id, "jpeg": base64.b64encode(h.jpeg).decode(), "x": h.x, "y": h.y,
                        "yaw_deg": h.yaw_deg, "body_height": h.body_height, "t": h.t, "room": h.room,
                        "mission": h.mission, "obstacles": h.obstacles.tolist(), "score": h.score}
                        for h in hits])
                self._json(404, {"error": "no such path"})
            except Exception as e:
                self._json(500, {"error": f"{type(e).__name__}: {e}"})

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"[visual] ready on 127.0.0.1:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
