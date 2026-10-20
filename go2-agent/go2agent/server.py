"""L1: the Go2 as an MCP server.

Steps 1-3 of docs/plan-l1-mcp.md: state, the map, the camera, posture,
stop, motion in bands (move/turn) and go_to over the waypoint graph, all
behind the deterministic L2 gate, with every call written to the audit
journal. Perception through Jev comes next; its tools slot in here.

Whoever drives this server -- a cloud LLM, a local one, or a Jev router --
sees the same tools and schemas. No tool takes a free number.

  go2-mcp --config config/sim.yaml                      # stdio
  go2-mcp --config config/sim.yaml --http --port 8765   # Streamable HTTP
"""
import argparse
import base64
import json
import math
import threading
import time
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Literal

import anyio
import yaml
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ResourceNotFoundError
from mcp_types import CallToolResult, ImageContent, TextContent, ToolAnnotations
from pydantic import BaseModel

from . import geometry as geo
from .backend.go2 import BackendError, Busy, Go2Backend, Motion, RobotState
from .nav import DOOR_PREFIX, Graph, ObstacleGrid
from .safety import Decision, Journal, RateLimit, SafetyGate
from .world import World

# Bands: the model picks the meaning, the code owns the metres and degrees.
DISTANCES = {"step": 0.3, "short": 1.0, "medium": 2.5}
ANGLES = {"slight": 20.0, "quarter": 90.0, "half": 180.0}
Direction = Literal["forward", "back", "left", "right"]
Distance = Literal["step", "short", "medium"]
Side = Literal["left", "right"]
Angle = Literal["slight", "quarter", "half"]

AT_PLACE = 0.3          # m: closer than this to a place counts as being there
FACE_TOL = 4.0          # deg: smaller heading changes are not worth a turn
LEG_MARGIN = 0.20       # m free beyond a go_to leg's end (a move asks for 0.35)
LEG_STOP = 0.15         # m: the watchdog's obstacle stop on a go_to leg
DETOUR_MARGIN = 0.05    # the same for a detour corner: A* already kept the body clear
DETOUR_STOP = 0.10
REPLANS = 3             # a blocked leg is planned again this often, then go_to gives up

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
Places you can refer to are listed by list_places and in the robot://map resource;
go_to walks to one of them by itself, through the doorways, and is the usual way to get around.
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
    at_place: str | None = None    # a named place within 0.3 m


class MotionOut(BaseModel):
    status: Literal["done", "blocked", "timeout", "stopped", "cancelled", "error", "rejected"]
    detail: str
    moved_m: float = 0.0
    turned_deg: float = 0.0
    duration_s: float = 0.0
    status_after: Status


class Leg(BaseModel):
    kind: Literal["turn", "move", "face"]
    to: str
    status: str
    detail: str
    moved_m: float = 0.0
    turned_deg: float = 0.0


class GoToOut(BaseModel):
    status: Literal["reached", "blocked", "rejected", "stopped", "cancelled", "timeout", "error",
                    "no_route"]
    detail: str
    place: str
    reached: bool
    distance_left_m: float
    route: list[str]               # the nodes planned, doorways and their approach points included
    legs: list[Leg]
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
    near = min(world.places.values(), key=lambda p: math.hypot(p.x - s.x, p.y - s.y), default=None)
    at = near.name if near and math.hypot(near.x - s.x, near.y - s.y) < AT_PLACE else None
    return Status(connected=s.connected, mode=s.mode, standing=s.standing,
                  x=round(s.x, 3), y=round(s.y, 3), yaw_deg=round(s.yaw_deg, 1),
                  room=world.room_of(s.x, s.y), body_height=round(s.body_height, 3),
                  speed=round(s.speed, 3), at_place=at)


def build_server(backend: Go2Backend, world: World, gate: SafetyGate | None = None,
                 journal: Journal | None = None) -> MCPServer:
    mcp = MCPServer("go2", instructions=INSTRUCTIONS, version="0.3.0")
    gate = gate or SafetyGate(world)
    journal = journal or Journal()
    graph = Graph(world)
    grid = ObstacleGrid(world)
    backend.cloud_listeners.append(grid.integrate)
    nav = {"active": False}            # a go_to holds the robot between its legs too
    PlaceName = Literal[tuple(world.places)]

    def busy() -> bool:
        return backend.motion.locked() or nav["active"]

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

    async def motion(rec: dict, fn, *args, **kw) -> Motion:
        """Run a move/turn in a worker thread. If the MCP request is cancelled
        (client cancels or goes away), the loop is told to end and StopMove is
        sent right away, before the cancellation finishes."""
        cancel = threading.Event()
        try:
            return await anyio.to_thread.run_sync(partial(fn, *args, cancel=cancel, **kw),
                                                  abandon_on_cancel=True)
        except anyio.get_cancelled_exc_class():
            cancel.set()
            with anyio.CancelScope(shield=True):
                try:
                    await call(backend.stop)
                except BackendError as e:
                    rec["error"] = f"StopMove on cancel: {e}"
            raise

    async def run_motion(rec: dict, fn, *args) -> MotionOut:
        try:
            m = await motion(rec, fn, *args)
        except Busy as e:
            d = Decision()
            d.add("one_at_a_time", False, str(e))
            return rejected(rec, d)
        out = MotionOut(status=m.status, detail=m.detail, moved_m=m.moved_m, turned_deg=m.turned_deg,
                        duration_s=m.duration_s, status_after=_status(backend.state(), world))
        rec["result"] = out.model_dump(exclude={"status_after"})
        rec["pose_after"] = pose()
        rec["diag"] = m.diag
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
            xy, age = backend.obstacles(with_height=True)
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
            d = gate.check_posture(backend.state(), busy())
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
            d = gate.check_posture(backend.state(), busy())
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
            xy, age = backend.obstacles(with_height=True)
            d = gate.check_move(backend.state(), xy, age, busy(),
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
            xy, age = backend.obstacles(with_height=True)
            d = gate.check_turn(backend.state(), xy, age, busy())
            if not d.allowed:
                return rejected(rec, d)
            rec.update(decision="pass", checks=d.to_json())
            deg = ANGLES[angle] * (1 if direction == "left" else -1)
            return await run_motion(rec, backend.turn, deg)

    @mcp.tool(annotations=MOVES_ROBOT)
    async def go_to(place: PlaceName, ctx: Context) -> GoToOut:
        """Walk to a named place from list_places by itself: it plans a route through the
        doorways, walks around things lying in the way, and ends facing the way the place
        describes. Every leg passes the same safety checks as move and turn. Only when there
        is no way around (a doorway or the whole passage blocked) does it end with "blocked",
        the robot standing where it stopped. stop ends it at once."""
        target = world.places[place]
        with journal.call("go_to", {"place": place}, pose()) as rec:
            t0 = time.monotonic()
            legs: list[Leg] = []
            route: list[str] = []

            def finish(status: str, detail: str) -> GoToOut:
                s = backend.state()
                left = math.hypot(target.x - s.x, target.y - s.y)
                o = GoToOut(status=status, detail=detail, place=place, reached=left < AT_PLACE,
                            distance_left_m=round(left, 2), route=route, legs=legs,
                            duration_s=round(time.monotonic() - t0, 2),
                            status_after=_status(s, world))
                rec.update(result=o.model_dump(exclude={"status_after"}), pose_after=pose())
                if status == "rejected":
                    rec["outcome"] = "rejected"
                return o

            async def leg(kind: str, to: str, check: Decision, fn, *args, **kw) -> Leg:
                if not check.allowed:
                    rec.setdefault("leg_checks", []).append({"to": to, "checks": check.to_json()})
                    legs.append(Leg(kind=kind, to=to, status="rejected", detail=check.reason))
                    return legs[-1]
                try:
                    m = await motion(rec, fn, *args, **kw)
                except Busy as e:
                    legs.append(Leg(kind=kind, to=to, status="rejected", detail=str(e)))
                    return legs[-1]
                legs.append(Leg(kind=kind, to=to, status=m.status, detail=m.detail,
                                moved_m=m.moved_m, turned_deg=m.turned_deg))
                return legs[-1]

            def turn_check() -> Decision:
                xy, age = backend.obstacles(with_height=True)
                return gate.check_turn(backend.state(), xy, age, backend.motion.locked(), spend=False)

            d = gate.check_go_to(backend.state(), busy())
            rec.update(decision="pass" if d.allowed else "rejected", checks=d.to_json())
            if not d.allowed:
                return finish("rejected", d.reason)
            s = backend.state()
            nodes = graph.route(s.x, s.y, place)
            if nodes is None:
                return finish("no_route", f"no route from ({s.x:.1f}, {s.y:.1f}) to {place}")
            route[:] = [n.name for n in nodes]
            stops = backend.stops
            nav["active"] = True
            rec["plans"] = []

            async def walk(x: float, y: float, to: str, final: bool) -> Leg | None:
                """Turn towards (x, y) and walk straight there; the failing leg, if any."""
                for kind in ("turn", "move"):
                    if backend.stops != stops:
                        return Leg(kind=kind, to=to, status="stopped", detail="stop was called")
                    s = backend.state()
                    dx, dy = x - s.x, y - s.y
                    dist = math.hypot(dx, dy)
                    if kind == "turn":
                        delta = math.degrees(geo.wrap(math.atan2(dy, dx) - math.radians(s.yaw_deg)))
                        if dist < 0.05 or abs(delta) < FACE_TOL:
                            continue
                        r = await leg("turn", to, turn_check(), backend.turn, delta)
                    else:
                        if dist < 0.05:
                            continue
                        xy, age = backend.obstacles(with_height=True)
                        margin = LEG_MARGIN if final else DETOUR_MARGIN
                        check = gate.check_move(s, xy, age, backend.motion.locked(), "forward", dist,
                                                margin=margin, spend=False)
                        short = geo.clearance(xy, "forward") - margin
                        if to == place and final and not check.allowed and 0.05 < short < dist \
                                and dist - short < AT_PLACE - 0.05 and \
                                [c.rule for c in check.checks if not c.ok] == ["path_clear"]:
                            # The place faces furniture and we come in at an angle: stop
                            # short of it, still within AT_PLACE of the place.
                            dist = short
                            check = gate.check_move(s, xy, age, backend.motion.locked(), "forward", dist,
                                                    margin=margin, spend=False)
                        r = await leg("move", to, check, backend.move, "forward", dist,
                                      stop_margin=LEG_STOP if final else DETOUR_STOP)
                    if r.status != "done":
                        return r
                return None

            def room_with(x0, y0, x1, y1) -> dict | None:
                for r in world.rooms.values():
                    if r["x"][0] <= min(x0, x1) and max(x0, x1) <= r["x"][1] and \
                            r["y"][0] <= min(y0, y1) and max(y0, y1) <= r["y"][1]:
                        return r
                return None

            try:
                prev = None
                for i, node in enumerate(nodes):
                    await ctx.report_progress(i, len(nodes) + 1, f"to {node.name}")
                    door = lambda n: n is not None and n.startswith(DOOR_PREFIX) and ":" not in n
                    for attempt in range(REPLANS + 1):
                        s = backend.state()
                        room = None if door(node.name) or door(prev) else \
                            room_with(s.x, s.y, node.x, node.y)
                        if room is None:                   # through a doorway: straight
                            pts = [(node.x, node.y)]
                        else:
                            pts = await anyio.to_thread.run_sync(
                                grid.plan, (s.x, s.y), (node.x, node.y), room)
                            if pts is None:
                                return finish("blocked", f"no way around the obstacles to {node.name}")
                        rec["plans"].append({"to": node.name, "attempt": attempt,
                                             "points": [(round(x, 2), round(y, 2)) for x, y in pts]})
                        bad = None
                        for k, (x, y) in enumerate(pts):
                            last = k == len(pts) - 1
                            bad = await walk(x, y, node.name if last else f"{node.name} (detour {k + 1})", last)
                            if bad:
                                break
                        if bad is None:
                            break
                        s = backend.state()
                        if node.name == place and bad.status in ("blocked", "rejected") and \
                                math.hypot(target.x - s.x, target.y - s.y) < AT_PLACE:
                            break                          # close enough; only the facing turn is left
                        lidar = bad.status == "blocked" or (
                            bad.status == "rejected" and ("free forward" in bad.detail or "turning in place" in bad.detail))
                        if not lidar or room is None or attempt == REPLANS:
                            near = math.hypot(target.x - backend.state().x, target.y - backend.state().y) < AT_PLACE
                            status = "reached" if bad.status == "blocked" and near else bad.status
                            return finish(status, f"{bad.kind} towards {bad.to}: {bad.detail}")
                        await anyio.sleep(0.5)             # a few fresh clouds into the grid, then re-plan
                    prev = node.name
                await ctx.report_progress(len(nodes), len(nodes) + 1, f"facing {target.yaw:g} deg")
                delta = geo.wrap(math.radians(target.yaw - backend.state().yaw_deg))
                if abs(math.degrees(delta)) >= FACE_TOL and backend.stops == stops:
                    r = await leg("face", place, turn_check(), backend.turn, math.degrees(delta))
                    if r.status != "done":
                        return finish("reached" if r.status == "rejected" else r.status,
                                      f"arrived, but could not turn to face {target.yaw:g} deg: {r.detail}")
                if backend.stops != stops:
                    return finish("stopped", "stop was called")
                return finish("reached", f"at {place}: {target.description}")
            finally:
                nav["active"] = False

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
