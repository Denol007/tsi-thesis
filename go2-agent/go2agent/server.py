"""L1: the Go2 as an MCP server.

Steps 1-2 of docs/plan-l1-mcp.md: state, the map, the camera, posture,
stop, and motion in bands (move/turn) behind the deterministic L2 gate, with
every call written to the audit journal. Navigation and perception through
Jev come next; their tools slot in here.

Whoever drives this server -- a cloud LLM, a local one, or a Jev router --
sees the same tools and schemas. No tool takes a free number.

  go2-mcp --config config/sim.yaml                      # stdio
  go2-mcp --config config/sim.yaml --http --port 8765   # Streamable HTTP
"""
import argparse
import base64
import json
import threading
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Literal

import anyio
import yaml
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ResourceNotFoundError
from mcp_types import CallToolResult, ImageContent, TextContent, ToolAnnotations
from pydantic import BaseModel

from . import geometry as geo
from .backend.go2 import BackendError, Busy, Go2Backend, Motion, RobotState
from .safety import Decision, Journal, RateLimit, SafetyGate
from .world import World

# Bands: the model picks the meaning, the code owns the metres and degrees.
DISTANCES = {"step": 0.3, "short": 1.0, "medium": 2.5}
ANGLES = {"slight": 20.0, "quarter": 90.0, "half": 180.0}
Direction = Literal["forward", "back", "left", "right"]
Distance = Literal["step", "short", "medium"]
Side = Literal["left", "right"]
Angle = Literal["slight", "quarter", "half"]

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True,
                            open_world_hint=False)
MOVES_ROBOT = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False,
                              open_world_hint=True)
STOPS_ROBOT = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True,
                              open_world_hint=True)

INSTRUCTIONS = """\
You control a Unitree Go2 quadruped (no arm: it cannot pick anything up) in an apartment.
Call get_status first. The robot must stand_up before it can move. Use capture to see what
is in front of it; the camera sits low (0.33 m) and cannot see the floor closer than ~0.6 m.
Places you can refer to are listed by list_places and in the robot://map resource.
move and turn take bands, not numbers: distance step/short/medium = 0.3/1.0/2.5 m, angle
slight/quarter/half = 20/90/180 degrees. A safety layer checks every motion against the map,
the LiDAR and the robot's state; a "rejected" result says which rule failed and why, and
nothing was sent to the robot. check_path tells you which distances fit before you move.
stop always works and takes effect immediately, also during a running move or turn."""


class Status(BaseModel):
    connected: bool
    mode: str
    standing: bool
    x: float
    y: float
    yaw_deg: float
    room: str | None
    body_height: float
    speed: float


class MotionOut(BaseModel):
    status: Literal["done", "blocked", "timeout", "stopped", "cancelled", "error", "rejected"]
    detail: str
    moved_m: float = 0.0
    turned_deg: float = 0.0
    duration_s: float = 0.0
    status_after: Status


class PathOut(BaseModel):
    direction: str
    clear_m: float | None          # free space from the body edge; None = unlimited
    fits: list[str]                # distance bands a move would be allowed to take
    lidar_ok: bool


class PlaceOut(BaseModel):
    name: str
    room: str
    description: str


def _status(s: RobotState, world: World) -> Status:
    return Status(connected=s.connected, mode=s.mode, standing=s.standing,
                  x=round(s.x, 3), y=round(s.y, 3), yaw_deg=round(s.yaw_deg, 1),
                  room=world.room_of(s.x, s.y), body_height=round(s.body_height, 3),
                  speed=round(s.speed, 3))


def build_server(backend: Go2Backend, world: World, gate: SafetyGate | None = None,
                 journal: Journal | None = None) -> MCPServer:
    mcp = MCPServer("go2", instructions=INSTRUCTIONS, version="0.2.0")
    gate = gate or SafetyGate(world)
    journal = journal or Journal()

    async def call(fn, *args):
        """SDK calls block; keep them off the event loop."""
        return await anyio.to_thread.run_sync(fn, *args)

    def pose() -> dict:
        s = _status(backend.state(), world)
        return {"x": s.x, "y": s.y, "yaw_deg": s.yaw_deg, "room": s.room, "mode": s.mode}

    def rejected(rec: dict, d: Decision) -> MotionOut:
        rec.update(decision="rejected", checks=d.to_json(), outcome="rejected")
        out = MotionOut(status="rejected", detail=d.reason, status_after=_status(backend.state(), world))
        rec["result"] = out.model_dump(exclude={"status_after"})
        return out

    async def run_motion(rec: dict, fn, *args) -> MotionOut:
        """Run a move/turn in a worker thread. If the MCP request is cancelled
        (client cancels or goes away), the loop is told to end and StopMove is
        sent right away, before the cancellation finishes."""
        cancel = threading.Event()
        try:
            m: Motion = await anyio.to_thread.run_sync(partial(fn, *args, cancel=cancel),
                                                       abandon_on_cancel=True)
        except anyio.get_cancelled_exc_class():
            cancel.set()
            with anyio.CancelScope(shield=True):
                try:
                    await call(backend.stop)
                except BackendError as e:
                    rec["error"] = f"StopMove on cancel: {e}"
            raise
        except Busy as e:
            d = Decision()
            d.add("one_at_a_time", False, str(e))
            return rejected(rec, d)
        out = MotionOut(status=m.status, detail=m.detail, moved_m=m.moved_m, turned_deg=m.turned_deg,
                        duration_s=m.duration_s, status_after=_status(backend.state(), world))
        rec["result"] = out.model_dump(exclude={"status_after"})
        rec["pose_after"] = pose()
        return out

    # ------------------------------------------------------------ read-only
    @mcp.tool(annotations=READ_ONLY)
    async def get_status() -> Status:
        """Where the robot is, which room, whether it is standing, and its motion mode."""
        with journal.call("get_status", {}) as rec:
            s = _status(backend.state(), world)
            rec["result"] = s.model_dump()
            return s

    @mcp.tool(annotations=READ_ONLY)
    async def list_places() -> list[PlaceOut]:
        """The named places in the apartment the robot can be sent to."""
        with journal.call("list_places", {}):
            return [PlaceOut(name=p.name, room=p.room, description=p.description)
                    for p in world.places.values()]

    @mcp.tool(annotations=READ_ONLY)
    async def check_path(direction: Direction) -> PathOut:
        """How much free space the LiDAR sees in a direction, and which move distances
        (step/short/medium) the safety layer would allow there right now."""
        with journal.call("check_path", {"direction": direction}, pose()) as rec:
            xy, age = backend.obstacles()
            ok = age < 0.5
            clear = geo.clearance(xy, direction) if ok else 0.0
            fits = [k for k, v in DISTANCES.items() if ok and clear >= v + gate.path_margin]
            out = PathOut(direction=direction, clear_m=None if clear == float("inf") else round(clear, 2),
                          fits=fits, lidar_ok=ok)
            rec["result"] = out.model_dump()
            return out

    # --------------------------------------------------------------- motion
    @mcp.tool(annotations=MOVES_ROBOT)
    async def stand_up() -> Status:
        """Stand up into a balanced stand, ready to walk. Does nothing if already standing."""
        with journal.call("stand_up", {}, pose()) as rec:
            d = gate.check_posture(backend.state(), backend.motion.locked())
            rec.update(decision="pass" if d.allowed else "rejected", checks=d.to_json())
            if not d.allowed:
                raise BackendError(f"stand_up rejected: {d.reason}")
            s = _status(await call(backend.stand_up), world)
            rec["result"] = s.model_dump()
            return s

    @mcp.tool(annotations=MOVES_ROBOT)
    async def lie_down() -> Status:
        """Lie down on the floor. The robot cannot walk until it stands up again."""
        with journal.call("lie_down", {}, pose()) as rec:
            d = gate.check_posture(backend.state(), backend.motion.locked())
            rec.update(decision="pass" if d.allowed else "rejected", checks=d.to_json())
            if not d.allowed:
                raise BackendError(f"lie_down rejected: {d.reason}")
            s = _status(await call(backend.lie_down), world)
            rec["result"] = s.model_dump()
            return s

    @mcp.tool(annotations=STOPS_ROBOT)
    async def stop() -> Status:
        """Stop all motion now and hold a stand. Always allowed, takes effect immediately,
        and ends a running move or turn."""
        with journal.call("stop", {}, pose()) as rec:
            rec["decision"] = "pass (never gated)"
            s = _status(await call(backend.stop), world)
            rec["result"] = s.model_dump()
            return s

    @mcp.tool(annotations=MOVES_ROBOT)
    async def move(direction: Direction, distance: Distance) -> MotionOut:
        """Walk straight without turning: forward, back, or sideways (left/right).
        distance: step = 0.3 m, short = 1.0 m, medium = 2.5 m. Stops by itself in front
        of an obstacle (status "blocked")."""
        args = {"direction": direction, "distance": distance}
        with journal.call("move", args, pose()) as rec:
            xy, age = backend.obstacles()
            d = gate.check_move(backend.state(), xy, age, backend.motion.locked(),
                                direction, DISTANCES[distance])
            if not d.allowed:
                return rejected(rec, d)
            rec.update(decision="pass", checks=d.to_json())
            return await run_motion(rec, backend.move, direction, DISTANCES[distance])

    @mcp.tool(annotations=MOVES_ROBOT)
    async def turn(direction: Side, angle: Angle) -> MotionOut:
        """Turn in place. angle: slight = 20, quarter = 90, half = 180 degrees."""
        args = {"direction": direction, "angle": angle}
        with journal.call("turn", args, pose()) as rec:
            xy, age = backend.obstacles()
            d = gate.check_turn(backend.state(), xy, age, backend.motion.locked())
            if not d.allowed:
                return rejected(rec, d)
            rec.update(decision="pass", checks=d.to_json())
            deg = ANGLES[angle] * (1 if direction == "left" else -1)
            return await run_motion(rec, backend.turn, deg)

    # --------------------------------------------------------------- camera
    @mcp.tool(annotations=READ_ONLY)
    async def capture() -> CallToolResult:
        """Take a photo with the front camera. Returns the image and a frame_id to refer to it later."""
        with journal.call("capture", {}, pose()) as rec:
            f = await call(backend.capture)
            meta = {"frame_id": f.id, "width": f.width, "height": f.height,
                    "x": round(f.x, 3), "y": round(f.y, 3), "yaw_deg": round(f.yaw_deg, 1),
                    "room": world.room_of(f.x, f.y)}
            rec["result"] = meta
        return CallToolResult(
            content=[ImageContent(type="image", data=base64.b64encode(f.jpeg).decode(),
                                  mime_type="image/jpeg"),
                     TextContent(type="text", text=json.dumps(meta))],
            structured_content=meta)

    # ------------------------------------------------------------ resources
    @mcp.resource("robot://map", mime_type="application/json")
    def robot_map() -> str:
        """Named places (x, y, yaw, room, description) and room bounds, in the odom frame."""
        return json.dumps(world.to_json())

    @mcp.resource("robot://status", mime_type="application/json")
    def robot_status() -> str:
        """The same as get_status."""
        return _status(backend.state(), world).model_dump_json()

    @mcp.resource("robot://frames/{frame_id}", mime_type="image/jpeg")
    def robot_frame(frame_id: str) -> bytes:
        """A frame taken earlier by capture, by its frame_id (the last 64 are kept)."""
        f = backend.frames.get(frame_id)
        if f is None:
            raise ResourceNotFoundError(
                f"no frame {frame_id!r} (only the last {backend.frames.capacity} are kept)")
        return f.jpeg

    @mcp.resource("robot://audit/recent", mime_type="application/json")
    def audit_recent() -> str:
        """The last 50 tool calls: arguments, the safety decision with every rule checked, outcome."""
        return json.dumps(journal.recent(50), default=str)

    return mcp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config" / "sim.yaml"))
    ap.add_argument("--http", action="store_true", help="Streamable HTTP instead of stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    base = Path(a.config).resolve().parent
    world = World.load((base / cfg["waypoints"]).resolve())
    backend = Go2Backend(interface=cfg["interface"], domain=cfg.get("domain", 0),
                         lidar_mount=tuple(cfg.get("lidar_mount", (0.19, 0.0, 0.06)))).start()
    rl = cfg.get("rate_limit", {})
    gate = SafetyGate(world, no_go=cfg.get("no_go", []),
                      rate=RateLimit(rl.get("calls", 30), rl.get("window_s", 60.0)))
    journal = Journal((base / cfg.get("journal_dir", "../runs")).resolve()
                      / f"go2-mcp-{datetime.now():%Y%m%d-%H%M%S}.jsonl")
    server = build_server(backend, world, gate, journal)
    if a.http:
        server.run("streamable-http", host=a.host, port=a.port)
    else:
        server.run("stdio")


if __name__ == "__main__":
    main()
