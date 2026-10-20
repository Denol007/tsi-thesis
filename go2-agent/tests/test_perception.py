"""find_object, look_around, approach and describe_scene.

Camera geometry on its own first; then the tools in the simulator with the
oracle judge (deterministic, free); then one run with the real Jev, skipped
without TYPESAFE_API_KEY -- the plan's bar for step 4: find the sneaker and
walk up to it.

The simulator part shares one apartment and runs in order:
  hallway opening, facing west -> find the sneaker 3.3 m away -> approach
  near -> approach close -> things that are not there -> look_around.
"""
import json
import math
import os

import numpy as np
import pytest
from mcp import Client

from conftest import SIM
from go2agent.judge.vision import JevVision
from go2agent.perception import camera
from go2agent.safety import Journal, SafetyGate
from go2agent.server import build_server
from oracle_vision import OracleVision, truth_distance

GT = SIM / "sim" / "model" / "go2_apartment.groundtruth.json"
OBJ = json.loads(GT.read_text())["objects"]


# ---------------------------------------------------------- geometry only
def test_bearing_and_floor_depth():
    assert camera.bearing(0.5) == 0.0
    assert camera.bearing(0.0) == pytest.approx(camera.HFOV / 2, abs=1e-6)
    assert camera.bearing(1.0) < 0                                  # right is negative
    assert camera.floor_depth(0.5, 0.32) is None                    # the horizon
    assert camera.floor_depth(1.0, 0.32) == pytest.approx(0.32 / math.tan(math.radians(29)), rel=1e-6)


def test_locate_prefers_an_agreeing_lidar():
    box = (0.45, 0.55, 0.55, 0.6)                                   # straight ahead, below the horizon
    d_cam = camera.floor_depth(0.6, 0.32)
    near = np.array([[camera.CAM_X + d_cam * 0.9, 0.0, 0.1]], dtype=np.float32)
    s = camera.locate(box, 0.32, near, 0.0, 0.0, 0.0)
    assert s.source == "floor+lidar" and s.distance_m == pytest.approx(d_cam * 0.9, abs=0.01)
    closer = np.array([[camera.CAM_X + d_cam * 0.4, 0.0, 0.3]], dtype=np.float32)
    s = camera.locate(box, 0.32, closer, 0.0, 0.0, 0.0)
    assert s.source.startswith("floor (lidar") and s.distance_m == pytest.approx(d_cam, abs=0.01)
    behind = np.array([[camera.CAM_X + d_cam * 1.25, 0.0, 0.3]], dtype=np.float32)
    s = camera.locate(box, 0.32, behind, 0.0, 0.0, 0.0)              # the rows passed over it
    assert s.source == "floor" and s.distance_m == pytest.approx(d_cam, abs=0.01)
    high = np.array([[camera.CAM_X + d_cam * 0.95, 0.0, 0.5]], dtype=np.float32)
    assert camera.locate(box, 0.32, high, 0.0, 0.0, 0.0).source == "floor"   # above the thing
    s = camera.locate((0.45, 0.2, 0.55, 0.4), 0.32, near, 1.0, 2.0, 90.0)   # on furniture: LiDAR only
    assert s.source == "lidar"
    assert s.x == pytest.approx(1.0, abs=0.01) and s.y > 2.0       # facing +y


# -------------------------------------------------------------- simulator
@pytest.fixture(scope="module")
def journal(tmp_path_factory):
    return Journal(tmp_path_factory.mktemp("journal") / "calls.jsonl")


@pytest.fixture(scope="module")
def oracle(world):
    return OracleVision(GT, world)


@pytest.fixture
def server(sim, backend, world, journal, oracle):
    return build_server(backend, world, SafetyGate(world), journal, vision=oracle)


async def call(c, tool, **args):
    r = await c.call_tool(tool, args)
    assert not r.is_error, r.content
    return r.structured_content


async def test_find_the_sneaker_across_the_hallway(server, backend):
    async with Client(server) as c:
        await call(c, "stand_up")
        assert (await call(c, "go_to", place="door_living"))["status"] == "reached"
        await call(c, "turn", direction="left", angle="half")
        o = await call(c, "find_object", target="white sneaker")
    assert o["seen"] and o["sure"] and o["how_many"] == "one"
    truth = truth_distance(backend, OBJ, "sneakers")
    assert abs(o["distance_m"] - truth) < 0.15 * truth, (o, truth)
    # x, y is the front of the thing as seen (its bottom edge), not its centre
    assert math.hypot(o["x"] - OBJ["sneakers"]["x"], o["y"] - OBJ["sneakers"]["y"]) < 0.4, o
    assert o["bearing_deg"] < 0                                      # to the right of the robot
    assert o["room"] == "hallway"


async def test_approach_near(server, backend):
    async with Client(server) as c:
        r = await call(c, "approach", target="white sneaker", stop_at="near")
    assert r["status"] == "reached", r
    truth = truth_distance(backend, OBJ, "sneakers")
    assert 0.6 < truth < 1.0, truth
    assert r["looks"] >= 2 and r["frame_id"]


async def test_approach_close_ends_on_the_lidar(server, backend):
    async with Client(server) as c:
        r = await c.call_tool("approach", {"target": "white sneaker", "stop_at": "close"})
    assert any(b.type == "image" for b in r.content)                # the last photo comes back
    r = r.structured_content
    assert r["status"] == "reached", r
    truth = truth_distance(backend, OBJ, "sneakers")
    assert 0.3 < truth < 0.75, truth


async def test_what_is_not_there(server, backend):
    sent = backend.move_calls
    async with Client(server) as c:
        o = await call(c, "find_object", target="dog bowl")
        r = await call(c, "approach", target="dog bowl")
        scene = await call(c, "describe_scene")
    assert not o["seen"] and o["distance_m"] is None and o["box"] is None
    assert r["status"] == "not_seen" and r["looks"] == 2
    assert backend.move_calls == sent                                # it did not move for it
    assert "shoe" in scene["likely"] and "bowl" not in scene["likely"]
    assert scene["room"] == "hallway"


async def test_look_around_finds_and_faces(server, backend):
    async with Client(server) as c:
        await call(c, "turn", direction="left", angle="half")          # the sneaker is behind now
        assert not (await call(c, "find_object", target="white sneaker"))["seen"]
        r = await call(c, "look_around", target="white sneaker")
        o = await call(c, "find_object", target="white sneaker")
    assert r["status"] == "found" and len(r["looks"]) == 4
    assert sum(1 for lk in r["looks"] if lk["visible"] > 0.5) >= 1
    assert o["seen"] and abs(o["bearing_deg"]) < 10                  # facing it again


async def test_journal_has_the_judgements(journal):
    recs = [r for r in journal.recent(100) if r["tool"] in ("find_object", "approach", "look_around")]
    assert recs and all("judgements" in r for r in recs)
    for j in (j for r in recs for j in r["judgements"]):
        assert {"visible", "model", "ms", "frame_id"} <= set(j)


# ----------------------------------------------------------------- real Jev
@pytest.mark.skipif(not os.environ.get("TYPESAFE_API_KEY"), reason="needs TYPESAFE_API_KEY")
async def test_jev_finds_and_reaches_the_sneaker(sim, backend, world, journal):
    """The step-4 bar with the real judge: from the shoe rack's side of the hallway,
    find the white sneaker and walk up to it."""
    server = build_server(backend, world, SafetyGate(world), journal, vision=JevVision())
    async with Client(server) as c:
        assert (await call(c, "go_to", place="hallway"))["status"] == "reached"
        await call(c, "turn", direction="left", angle="half")          # face west, the rack ahead-right
        o = await call(c, "find_object", target="white sneaker")
        r = await call(c, "approach", target="white sneaker", stop_at="close")
    assert o["sure"], o
    assert math.hypot(o["x"] - OBJ["sneakers"]["x"], o["y"] - OBJ["sneakers"]["y"]) < 0.5, o
    assert r["status"] == "reached", r
    assert 0.25 < truth_distance(backend, OBJ, "sneakers") < 0.8
