"""The MCP skeleton end to end: MCP client -> server -> Go2Backend -> DDS -> simulator.

Tests run in order and share one simulator: lying -> standing -> camera -> lying.
"""
import base64, io, json

from mcp import Client
from PIL import Image

EXPECTED_TOOLS = {"get_status", "list_places", "check_path", "stand_up", "lie_down", "stop",
                  "move", "turn", "go_to", "capture", "describe_scene", "find_object", "look_around",
                  "approach", "start_mission", "ask_operator", "recall_object", "report"}


async def test_tools_and_annotations(server):
    async with Client(server) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
    assert EXPECTED_TOOLS <= set(tools)
    assert tools["get_status"].annotations.read_only_hint
    assert tools["capture"].annotations.read_only_hint
    assert tools["stand_up"].annotations.destructive_hint
    assert tools["move"].annotations.destructive_hint and tools["turn"].annotations.destructive_hint
    assert tools["check_path"].annotations.read_only_hint
    assert tools["find_object"].annotations.read_only_hint and tools["find_object"].annotations.open_world_hint
    assert tools["approach"].annotations.destructive_hint
    assert not tools["stop"].annotations.destructive_hint
    for name in EXPECTED_TOOLS:                          # nothing takes a free number
        props = tools[name].input_schema.get("properties", {})
        assert not any(p.get("type") in ("number", "integer") for p in props.values()), name


async def test_status_at_spawn(server):
    async with Client(server) as c:
        s = (await c.call_tool("get_status", {})).structured_content
    assert s["connected"] and not s["standing"]
    assert s["mode"] == "damping"
    assert s["room"] == "hallway"
    assert abs(s["x"]) < 0.3 and abs(s["y"]) < 0.3


async def test_list_places_and_map(server, world):
    async with Client(server) as c:
        places = (await c.call_tool("list_places", {})).structured_content["result"]
        res = await c.read_resource("robot://map")
    assert {p["name"] for p in places} == set(world.places)
    m = json.loads(res.contents[0].text)
    assert "objects" not in m, "the map must not leak ground-truth object positions"
    assert {p["name"] for p in m["places"]} == set(world.places)


async def test_stand_up(server):
    async with Client(server) as c:
        s = (await c.call_tool("stand_up", {})).structured_content
        again = (await c.call_tool("stand_up", {})).structured_content
    assert s["standing"] and s["mode"] == "balance_stand" and s["body_height"] > 0.25
    assert again["standing"]                              # idempotent when already up


async def test_capture(server, backend):
    async with Client(server) as c:
        r = await c.call_tool("capture", {})
        meta = r.structured_content
        img = next(b for b in r.content if b.type == "image")
        frame = await c.read_resource(f"robot://frames/{meta['frame_id']}")
    assert not r.is_error
    jpeg = base64.b64decode(img.data)
    assert Image.open(io.BytesIO(jpeg)).size == (1280, 720) == (meta["width"], meta["height"])
    assert meta["room"] == "hallway"
    assert backend.frames.get(meta["frame_id"]).jpeg == jpeg
    assert base64.b64decode(frame.contents[0].blob) == jpeg


async def test_unknown_frame_is_an_error(server):
    async with Client(server) as c:
        try:
            await c.read_resource("robot://frames/nope")
        except Exception as e:                            # MCPError from the server
            assert "no frame" in str(e)
        else:
            raise AssertionError("reading a missing frame should fail")


async def test_stop_and_lie_down(server):
    async with Client(server) as c:
        s = (await c.call_tool("stop", {})).structured_content
        assert s["connected"]
        s = (await c.call_tool("lie_down", {})).structured_content
    assert s["mode"] == "lying" and not s["standing"]


async def test_stdio_entrypoint(sim):
    """The real deployment shape: go2-mcp as its own process, spoken to over stdio."""
    import os, sys
    from pathlib import Path
    from mcp import StdioServerParameters
    root = Path(__file__).resolve().parents[1]
    params = StdioServerParameters(command=str(root / "scripts" / "run-mcp.sh"),
                                   args=["--config", str(root / "config" / "sim.yaml")],
                                   # no CYCLONEDDS_URI: the config's interface alone must do
                                   env={k: v for k, v in os.environ.items() if k != "CYCLONEDDS_URI"})
    async with Client(params) as c:
        s = (await c.call_tool("get_status", {})).structured_content
    assert s["connected"] and s["room"] == "hallway"
