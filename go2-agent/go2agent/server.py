"""L1: the Go2 as an MCP server.

Skeleton (step 1 of docs/plan-l1-mcp.md): state, the map, standing up and
down, stop, and the camera. Motion with distances, navigation, perception
through Jev and the L2 safety gate come next; their tools slot in here.

Whoever drives this server -- a cloud LLM, a local one, or a Jev router --
sees the same tools and schemas. No tool takes a free number.

  go2-mcp --config config/sim.yaml                      # stdio
  go2-mcp --config config/sim.yaml --http --port 8765   # Streamable HTTP
"""
import argparse
import base64
import json
from dataclasses import asdict
from pathlib import Path

import anyio
import yaml
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ResourceNotFoundError
from mcp_types import CallToolResult, ImageContent, TextContent, ToolAnnotations
from pydantic import BaseModel

from .backend.go2 import Go2Backend, RobotState
from .world import World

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
stop always works and takes effect immediately."""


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


class PlaceOut(BaseModel):
    name: str
    room: str
    description: str


def _status(s: RobotState, world: World) -> Status:
    return Status(connected=s.connected, mode=s.mode, standing=s.standing,
                  x=round(s.x, 3), y=round(s.y, 3), yaw_deg=round(s.yaw_deg, 1),
                  room=world.room_of(s.x, s.y), body_height=round(s.body_height, 3),
                  speed=round(s.speed, 3))


def build_server(backend: Go2Backend, world: World) -> MCPServer:
    mcp = MCPServer("go2", instructions=INSTRUCTIONS, version="0.1.0")

    async def call(fn, *args):
        """SDK calls block; keep them off the event loop."""
        return await anyio.to_thread.run_sync(fn, *args)

    # ------------------------------------------------------------ read-only
    @mcp.tool(annotations=READ_ONLY)
    async def get_status() -> Status:
        """Where the robot is, which room, whether it is standing, and its motion mode."""
        return _status(backend.state(), world)

    @mcp.tool(annotations=READ_ONLY)
    async def list_places() -> list[PlaceOut]:
        """The named places in the apartment the robot can be sent to."""
        return [PlaceOut(name=p.name, room=p.room, description=p.description)
                for p in world.places.values()]

    # --------------------------------------------------------------- motion
    @mcp.tool(annotations=MOVES_ROBOT)
    async def stand_up() -> Status:
        """Stand up into a balanced stand, ready to walk. Does nothing if already standing."""
        return _status(await call(backend.stand_up), world)

    @mcp.tool(annotations=MOVES_ROBOT)
    async def lie_down() -> Status:
        """Lie down on the floor. The robot cannot walk until it stands up again."""
        return _status(await call(backend.lie_down), world)

    @mcp.tool(annotations=STOPS_ROBOT)
    async def stop() -> Status:
        """Stop all motion now and hold a stand. Always allowed, takes effect immediately."""
        return _status(await call(backend.stop), world)

    # --------------------------------------------------------------- camera
    @mcp.tool(annotations=READ_ONLY)
    async def capture() -> CallToolResult:
        """Take a photo with the front camera. Returns the image and a frame_id to refer to it later."""
        f = await call(backend.capture)
        meta = {"frame_id": f.id, "width": f.width, "height": f.height,
                "x": round(f.x, 3), "y": round(f.y, 3), "yaw_deg": round(f.yaw_deg, 1),
                "room": world.room_of(f.x, f.y)}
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
    backend = Go2Backend(interface=cfg["interface"], domain=cfg.get("domain", 0)).start()
    server = build_server(backend, world)
    if a.http:
        server.run("streamable-http", host=a.host, port=a.port)
    else:
        server.run("stdio")


if __name__ == "__main__":
    main()
