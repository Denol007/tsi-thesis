"""go_to over the waypoint graph: the route planner alone, then a tour of the
apartment in the simulator.

The tour shares one simulator and runs in order:
  hallway -> bedroom -> kitchen -> bathroom -> tv -> front_door, then stop
  in the middle of a go_to, and a check of the journal.
"""
import math
import time

import anyio
import pytest
from mcp import Client

from go2agent.nav import Graph
from go2agent.safety import Journal, SafetyGate
from go2agent.server import build_server

TOUR = ["bedroom", "kitchen", "bathroom", "tv", "front_door"]


# ------------------------------------------------------------- planner only
def test_every_place_reaches_every_other(world):
    g = Graph(world)
    for a in world.places.values():
        for b in world.places:
            r = g.route(a.x, a.y, b)
            assert r is not None, f"{a.name} -> {b}"
            assert (r == [] and a.name == b) or r[-1].name == b


def test_doorways_are_crossed_straight(world):
    g = Graph(world)
    names = [n.name for n in g.route(0.0, 0.0, "bedroom")]
    assert names == ["door_bedroom:hallway", "door_bedroom", "door_bedroom:bedroom", "bedroom"]
    a, door, b = (g.nodes[n] for n in names[:3])
    assert a.x == door.x == b.x                      # perpendicular through the middle
    names = [n.name for n in g.route(0.0, 0.0, "kitchen")]
    assert names.index("door_living") < names.index("door_kitchen")


def test_route_from_anywhere_in_a_room(world):
    g = Graph(world)
    r = g.route(4.0, -2.5, "hallway")                # somewhere in the living room
    assert [n.name for n in r][:2] == ["door_living:living_room", "door_living"]
    with pytest.raises(KeyError):
        g.route(0, 0, "garage")


# ---------------------------------------------------------------- simulator
@pytest.fixture(scope="module")
def journal(tmp_path_factory):
    return Journal(tmp_path_factory.mktemp("journal") / "calls.jsonl")


@pytest.fixture
def server(sim, backend, world, journal):
    return build_server(backend, world, SafetyGate(world), journal)


async def call(c, tool, **args):
    r = await c.call_tool(tool, args)
    assert not r.is_error, r.content
    return r.structured_content


async def test_unknown_place_fails_validation(server):
    async with Client(server) as c:
        r = await c.call_tool("go_to", {"place": "garage"})
    assert r.is_error


async def test_go_to_needs_a_standing_robot(server, backend):
    sent = backend.move_calls
    async with Client(server) as c:
        r = await call(c, "go_to", place="bedroom")
    assert r["status"] == "rejected" and "not standing" in r["detail"]
    assert backend.move_calls == sent


@pytest.mark.parametrize("place", TOUR)
async def test_tour(server, backend, world, place):
    progress = []

    async def on_progress(p, total, message):
        progress.append((p, total, message))

    async with Client(server) as c:
        if not backend.state().standing:
            await call(c, "stand_up")
        r = (await c.call_tool("go_to", {"place": place}, progress_callback=on_progress)).structured_content
    s, p = backend.state(), world.places[place]
    assert r["status"] == "reached", r
    assert r["reached"] and r["status_after"]["at_place"] == place
    assert math.hypot(s.x - p.x, s.y - p.y) < 0.3
    assert abs((s.yaw_deg - p.yaw + 180) % 360 - 180) < 6
    assert world.room_of(s.x, s.y) == p.room
    assert [m for _, _, m in progress][:-1] == [f"to {n}" for n in r["route"]]


async def test_stop_ends_a_go_to(server, backend):
    out = {}
    async with Client(server) as c:
        async def walker():
            out["go"] = await call(c, "go_to", place="sofa")

        async with anyio.create_task_group() as tg:
            tg.start_soon(walker)
            await anyio.sleep(3.0)
            out["move"] = await call(c, "move", direction="forward", distance="step")
            await call(c, "stop")
            t0 = time.monotonic()
    assert out["go"]["status"] == "stopped", out["go"]
    assert out["move"]["status"] == "rejected" and "another motion" in out["move"]["detail"]
    assert not out["go"]["reached"]
    assert time.monotonic() - t0 < 2.0
    assert backend.state().speed < 0.1


async def test_journal_records_routes(journal):
    gos = [r for r in journal.recent(200) if r["tool"] == "go_to"]
    reached = [r for r in gos if r["result"]["status"] == "reached"]
    assert len(reached) == len(TOUR)
    for r in reached:
        assert r["result"]["route"][-1] == r["args"]["place"]
        assert r["result"]["legs"][-1]["status"] == "done"     # earlier legs may have been re-planned
        assert r["pose_after"]["room"] is not None
