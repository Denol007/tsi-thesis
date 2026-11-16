"""Explore mode: the agent gets no map. Places come from a person (remember_place),
and go_to walks back to them along the robot's own trail.

First the trail on its own; then the simulator: the robot is told "this is the
hallway", walks to the kitchen (driven here through a second, map-knowing
server, standing in for a person steering it), is told "this is the kitchen",
and then finds its way back to the hallway through the doorways by the trail
alone -- the explore server never had the map.
"""
import json
import math

from mcp import Client

from go2agent.nav.learned import LearnedWorld, Trail, simplify
from go2agent.safety import Journal, SafetyGate
from go2agent.server import build_server
from oracle_vision import OracleVision
from test_visual import GT


def test_trail_routes_along_where_it_walked():
    t = Trail()
    for k in range(41):                       # an L: 4 m east, then 4 m north
        t.add(min(k, 20) * 0.2, max(k - 20, 0) * 0.2)
    pts = t.route((0.0, 0.0), (4.0, 4.0))
    assert pts[-1] == (4.0, 4.0)
    assert any(math.hypot(x - 4.0, y) < 0.3 for x, y in pts)     # it keeps the corner
    assert len(pts) <= 3                                          # and little else
    assert t.route((0.0, 0.0), (0.0, 4.0)) is None                # never walked there
    assert t.route((2.0, 2.0), (4.0, 4.0)) is None                # nor from there


def test_trail_joins_where_it_crossed_itself():
    t = Trail()
    for k in range(14):                       # out east along y=0 ...
        t.add(k * 0.3, 0.0)
    for k in range(13, -1, -1):               # ... and back west, 0.3 m to the side
        t.add(k * 0.3, 0.3)
    a, b = t.nearest(0.0, 0.0)[0], t.nearest(0.0, 0.3)[0]
    assert b in t.edges[a]
    assert len(t.route((0.0, 0.0), (0.0, 0.3))) <= 2              # across, not round by the far end


def test_simplify_keeps_bends():
    line = [(x * 0.1, 0.0) for x in range(11)] + [(1.0, y * 0.1) for y in range(1, 11)]
    assert simplify(line, 0.05) == [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]


def test_learned_places_persist(tmp_path):
    w = LearnedWorld(tmp_path / "places.json")
    w.remember("кухня", 1.0, 2.0, 90.0, "fridge on the left")
    assert LearnedWorld(tmp_path / "places.json").places["кухня"].y == 2.0
    assert w.rooms == {} and w.room_of(1.0, 2.0) is None


async def call(c, tool, **args):
    r = await c.call_tool(tool, args)
    assert not r.is_error, r.content
    return r.structured_content


async def test_back_along_the_trail(sim, backend, world, tmp_path):
    learned = LearnedWorld(tmp_path / "places.json")
    gate = SafetyGate(world)                  # the operator's map stays with the safety layer
    explore = build_server(backend, learned, gate, Journal(tmp_path / "e.jsonl"),
                           vision=OracleVision(GT, world))
    steer = build_server(backend, world, gate, Journal(tmp_path / "s.jsonl"), vision=OracleVision(GT, world))
    async with Client(explore) as c, Client(steer) as person:
        tools = {t.name for t in (await c.list_tools()).tools}
        assert "remember_place" in tools
        st = await call(c, "get_status")
        assert st["room"] is None and st["at_place"] is None
        assert (await c.call_tool("list_places", {})).structured_content["result"] == []
        await call(c, "stand_up")
        await call(c, "remember_place", name="Прихожая", description="by the front door")
        assert (await call(person, "go_to", place="kitchen"))["status"] == "reached"
        await call(c, "remember_place", name="kitchen")
        m = json.loads((await c.read_resource("robot://map")).contents[0].text)
        assert m["rooms"] == {} and {p["name"] for p in m["places"]} == {"прихожая", "kitchen"}
        assert len(m["trail"]) > 20
        back = await call(c, "go_to", place="прихожая")
        assert back["status"] == "reached", back
        assert (await call(c, "get_status"))["at_place"] == "прихожая"
        r = await c.call_tool("go_to", {"place": "bedroom"})
        assert r.is_error and "Known places" in str(r.content)


# ------------------------------------------------------------ doorways
def test_turn_sweep_fits_a_small_turn_between_jambs():
    """In a 0.8 m doorway the full circle (0.42 m) never fits; a 20 degree turn does."""
    import numpy as np
    from go2agent import geometry as geo
    jambs = np.array([[x, s * 0.40, 0.5] for x in (0.0, 0.05) for s in (1, -1)], dtype=np.float32)
    assert geo.turn_margin(jambs)[0] < 0
    assert geo.turn_sweep(jambs, 20)[0] and geo.turn_sweep(jambs, -20)[0]
    assert not geo.turn_sweep(jambs, 90)[0]
    wall = np.array([[0.45, y, 0.5] for y in np.linspace(-0.5, 0.5, 21)], dtype=np.float32)
    assert not geo.turn_sweep(wall, 20)[0]                    # the front corner would reach it


def test_passage_finds_the_middle_of_a_doorway():
    import numpy as np
    from go2agent import geometry as geo
    ys = np.arange(-3, 3, 0.03)
    wall = np.array([[1.2, y, 0.5] for y in ys if not (0.1 < y < 0.9)], dtype=np.float32)
    bearing, free, _ = geo.passage(wall, need=1.0)
    assert abs(bearing - math.degrees(math.atan2(0.5, 1.2))) < 6 and free > 2.0
    assert geo.passage(np.array([[0.9, y, 0.5] for y in ys], dtype=np.float32), need=1.0) is None


async def test_go_through_doorways(sim, backend, world, tmp_path):
    """No map: from the hallway, through the doorway ahead into the living room in one call;
    then, back in the hallway, through the bedroom door on the left."""
    learned = LearnedWorld(tmp_path / "places.json")
    gate = SafetyGate(world)
    explore = build_server(backend, learned, gate, Journal(tmp_path / "e.jsonl"), vision=OracleVision(GT, world))
    steer = build_server(backend, world, gate, Journal(tmp_path / "s.jsonl"), vision=OracleVision(GT, world))
    async with Client(explore) as c, Client(steer) as person:
        await call(c, "stand_up")
        assert (await call(person, "go_to", place="hallway"))["status"] == "reached"
        r = await call(c, "go_through", side="ahead", distance="medium")
        s = backend.state()
        assert r["status"] == "passed" and s.x > 2.9 and abs(s.y) < 0.6, (r, s)      # the door is at x = 2.5
        assert world.room_of(s.x, s.y) == "living_room"
        assert (await call(person, "go_to", place="hallway"))["status"] == "reached"
        r = await call(c, "go_through", side="left", distance="short")
        s = backend.state()
        assert r["status"] == "passed" and world.room_of(s.x, s.y) == "bedroom", (r, s)


async def test_go_through_a_named_door(sim, backend, world, tmp_path):
    """Several doors open off the hallway. The person names one while the robot faces it;
    later, from elsewhere, go_through(door=...) walks back to that spot, faces the same way
    and goes through that door, not another."""
    learned = LearnedWorld(tmp_path / "places.json")
    gate = SafetyGate(world)
    explore = build_server(backend, learned, gate, Journal(tmp_path / "e.jsonl"), vision=OracleVision(GT, world))
    steer = build_server(backend, world, gate, Journal(tmp_path / "s.jsonl"), vision=OracleVision(GT, world))
    async with Client(explore) as c, Client(steer) as person:
        await call(c, "stand_up")
        assert (await call(person, "go_to", place="hallway"))["status"] == "reached"     # faces the living-room door
        await call(c, "remember_place", name="дверь в гостиную", description="doorway ahead")
        assert (await call(person, "go_to", place="shoe_rack"))["status"] == "reached"   # elsewhere, facing north
        r = await call(c, "go_through", door="Дверь в гостиную", distance="medium")
        s = backend.state()
        assert r["status"] == "passed" and world.room_of(s.x, s.y) == "living_room", (r, s)
        bad = await c.call_tool("go_through", {"door": "дверь в ванную"})
        assert bad.is_error and "Known places" in str(bad.content)
