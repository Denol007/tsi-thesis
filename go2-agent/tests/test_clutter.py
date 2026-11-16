"""go_to in a cluttered apartment: things lying on the routes, which the
waypoint graph knows nothing about. The robot has to see them with the LiDAR
and walk around them, without touching them.

The scene is the apartment plus two objects, written next to it at import:
  - a box (40 cm high) on the straight line from the spawn to the front door;
  - a flat thing (8 cm, shoe-sized) on the line into the living room.
"""
import math
import threading
import time

import pytest
from mcp import Client

from conftest import SIM
from go2agent.safety import Journal, SafetyGate
from go2agent.server import build_server

BOX = (-0.65, 0.0, 0.15, 0.15, 0.20)        # x, y, half sizes x, y, z
FLAT = (3.75, -0.40, 0.12, 0.06, 0.04)


def _scene():
    base = SIM / "sim" / "model" / "go2_apartment.xml"
    out = base.with_name("go2_apartment_clutter.xml")
    geoms = "".join(
        f'<geom name="clutter_{k}" type="box" size="{hx} {hy} {hz}" pos="{x} {y} {hz}" '
        f'rgba="0.55 0.35 0.2 1"/>\n'
        for k, (x, y, hx, hy, hz) in enumerate((BOX, FLAT)))
    xml = base.read_text()
    i = xml.rindex("</worldbody>")
    out.write_text(xml[:i] + geoms + xml[i:])
    return out


SCENE = _scene()


@pytest.fixture(scope="module")
def journal(tmp_path_factory):
    return Journal(tmp_path_factory.mktemp("journal") / "calls.jsonl")


@pytest.fixture
def server(sim, backend, world, journal):
    return build_server(backend, world, SafetyGate(world), journal)


def gap(x, y, obj):
    """Distance from a point to the object's footprint (0 inside)."""
    ox, oy, hx, hy, _ = obj
    return math.hypot(max(abs(x - ox) - hx, 0.0), max(abs(y - oy) - hy, 0.0))


class Track:
    """The robot's base positions, sampled while a go_to runs."""

    def __init__(self, backend):
        self.backend, self.pts, self._stop = backend, [], threading.Event()

    def __enter__(self):
        def run():
            while not self._stop.is_set():
                s = self.backend.state()
                self.pts.append((s.x, s.y))
                time.sleep(0.02)
        self._t = threading.Thread(target=run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()

    def closest(self, obj):
        return min(gap(x, y, obj) for x, y in self.pts)


async def go(c, place):
    r = await c.call_tool("go_to", {"place": place})
    assert not r.is_error, r.content
    return r.structured_content


async def test_around_a_box_to_the_front_door(server, backend, journal):
    async with Client(server) as c:
        await c.call_tool("stand_up", {})
        with Track(backend) as t:
            r = await go(c, "front_door")
    assert r["status"] == "reached", r
    plans = [p for p in journal.recent(5)[-1]["plans"] if p["to"] == "front_door"]
    assert len(plans[-1]["points"]) >= 2, f"walked straight: {plans}"
    assert t.closest(BOX) > 0.25, f"passed {t.closest(BOX):.2f} m from the box"


async def test_around_a_flat_thing_into_the_living_room(server, backend):
    async with Client(server) as c:
        with Track(backend) as t:
            r = await go(c, "living_room")
    assert r["status"] == "reached", r
    assert t.closest(BOX) > 0.25                         # past the box again, the other way
    assert t.closest(FLAT) > 0.15, f"passed {t.closest(FLAT):.2f} m from the flat thing"


async def test_the_detours_are_in_the_journal(journal):
    gos = [r for r in journal.recent(50) if r["tool"] == "go_to"]
    assert all(r["result"]["status"] == "reached" for r in gos)
    corners = sum(len(p["points"]) - 1 for r in gos for p in r["plans"])
    assert corners >= 2                                  # at least one detour corner per object


async def test_making_room_to_turn(server, backend):
    """Right up against the box, too close to turn in place: a look_around steps away
    first instead of refusing every turn (the route planner keeps 0.32 m from tall
    things, a turn needs 0.42 m -- a robot can end up where it cannot turn)."""
    import anyio
    async with Client(server) as c:
        assert (await go(c, "hallway"))["status"] == "reached"
        await c.call_tool("turn", {"direction": "left", "angle": "half"})    # face the box, west
    await anyio.to_thread.run_sync(lambda: backend.move("forward", 0.35, stop_margin=0.02))   # until the box stops it
    x_close = backend.state().x
    assert gap(x_close, backend.state().y, BOX) < 0.42                     # too close to turn
    async with Client(server) as c:
        r = (await c.call_tool("look_around", {})).structured_content
    assert r["status"] == "done", r
    assert backend.state().x > x_close + 0.05                              # it stepped back first
