"""move / turn behind L2, the motion watchdog, stop, cancellation, the journal.

One simulator for the module; tests run in order and share its state:

  spawn (0, 0) facing east -> short forward -> turn to face the hallway's north
  wall (0.6 m away) -> turn west -> towards the front door -> back east.
"""
import json
import time

import anyio
import pytest
from mcp import Client

from go2agent.safety import Journal, SafetyGate
from go2agent.server import build_server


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


def pose(backend):
    s = backend.state()
    return s.x, s.y, s.yaw_deg


def yaw_diff(a, b):
    return (a - b + 180) % 360 - 180


async def test_nothing_moves_while_lying(server, backend):
    sent = backend.move_calls
    async with Client(server) as c:
        r = await call(c, "move", direction="forward", distance="step")
    assert r["status"] == "rejected" and r["detail"].startswith("the robot is not standing")
    assert backend.move_calls == sent


async def test_stand_and_check_path(server):
    async with Client(server) as c:
        await call(c, "stand_up")
        fwd = await call(c, "check_path", direction="forward")
        left = await call(c, "check_path", direction="left")
    assert fwd["lidar_ok"] and fwd["fits"] == ["step", "short", "medium"]
    assert fwd["clear_m"] > 6                               # through the opening into the living room
    assert 0.5 < left["clear_m"] < 1.0                      # hallway's north wall
    assert left["fits"] == ["step"]


async def test_move_forward_short(server, backend):
    x0, y0, yaw0 = pose(backend)
    async with Client(server) as c:
        r = await call(c, "move", direction="forward", distance="short")
    x, y, yaw = pose(backend)
    assert r["status"] == "done", r
    assert abs(r["moved_m"] - 1.0) < 0.06 and abs((x - x0) - 1.0) < 0.06
    assert abs(y - y0) < 0.05 and abs(yaw_diff(yaw, yaw0)) < 3     # straight, no drift
    assert r["status_after"]["speed"] < 0.1                         # standing again


async def test_turn_left_quarter(server, backend):
    yaw0 = pose(backend)[2]
    async with Client(server) as c:
        r = await call(c, "turn", direction="left", angle="quarter")
    assert r["status"] == "done", r
    assert abs(yaw_diff(pose(backend)[2], yaw0 + 90)) < 3
    assert abs(r["turned_deg"] - 90) < 3


async def test_wall_ahead_rejects_before_moving(server, backend):
    """Facing the hallway's north wall from 0.6 m: not even a step fits. A move is cut
    down to what is free beyond the 0.35 m margin (at least 0.15 m), or refused; either
    way the margin to the wall is kept and nothing is sent for a refused call."""
    async with Client(server) as c:
        path = await call(c, "check_path", direction="forward")
        assert path["fits"] == [] and path["clear_m"] < 0.65
        for distance in ("medium", "step"):
            sent, p0 = backend.move_calls, pose(backend)
            free = (await call(c, "check_path", direction="forward"))["clear_m"]
            r = await call(c, "move", direction="forward", distance=distance)
            if free - 0.35 < 0.15:
                assert r["status"] == "rejected", r
                assert r["detail"].startswith("only 0.") and "free forward" in r["detail"]
                assert backend.move_calls == sent
                assert all(abs(a - b) < 0.02 for a, b in zip(pose(backend)[:2], p0[:2]))
            else:
                assert r["status"] == "done" and r["detail"].startswith("shortened to"), r
                assert r["moved_m"] <= free - 0.35 + 0.03, (r, free)
        left = (await call(c, "check_path", direction="forward"))["clear_m"]
    assert left >= 0.30, left                                   # the margin to the wall held


async def test_lidar_stop_inside_the_loop(server, backend):
    """The watchdog's own LiDAR stop, with L2 out of the way: walk at the front
    door asking for more than there is."""
    async with Client(server) as c:
        await call(c, "turn", direction="left", angle="quarter")       # face west
    m = await anyio.to_thread.run_sync(backend.move, "forward", 2.5)
    assert m.status == "blocked", m
    assert 1.8 < m.moved_m < 2.5
    assert m.clearance_m is not None and m.clearance_m > 0.18      # stopped clear of the door
    assert backend.state().speed < 0.05


async def test_geofence_rejects_leaving_the_apartment(server, backend):
    sent = backend.move_calls
    async with Client(server) as c:
        r = await call(c, "move", direction="forward", distance="short")
    assert r["status"] == "rejected" and "leaves the apartment" in r["detail"]
    assert backend.move_calls == sent


async def test_no_go_zone(sim, backend, world, journal):
    gate = SafetyGate(world, no_go=[{"name": "wet floor", "x": [-0.4, 0.4], "y": [-1.2, 1.0]}])
    sent = backend.move_calls
    async with Client(build_server(backend, world, gate, journal)) as c:
        r = await call(c, "move", direction="back", distance="medium")
    assert r["status"] == "rejected" and "no-go zone 'wet floor'" in r["detail"]
    assert backend.move_calls == sent


async def test_segment_timeout_stops_the_robot(backend):
    x0 = pose(backend)[0]
    m = await anyio.to_thread.run_sync(lambda: backend.move("back", 1.0, timeout_s=0.6))
    assert m.status == "timeout", m
    assert 0.0 < pose(backend)[0] - x0 < 0.6
    assert backend.state().speed < 0.05


async def test_stop_ends_a_running_move_and_others_wait(server, backend):
    out = {}
    async with Client(server) as c:
        async def mover():
            out["move"] = await call(c, "move", direction="back", distance="medium")

        async with anyio.create_task_group() as tg:
            tg.start_soon(mover)
            await anyio.sleep(0.8)
            out["busy"] = await call(c, "turn", direction="left", angle="slight")
            assert backend.state().speed > 0.15                       # it is really walking
            t0 = time.monotonic()
            await call(c, "stop")
            out["stop_s"] = time.monotonic() - t0
    assert out["busy"]["status"] == "rejected" and "another motion" in out["busy"]["detail"]
    assert out["move"]["status"] == "stopped", out["move"]
    assert out["move"]["moved_m"] < 1.5
    assert out["stop_s"] < 0.3
    assert backend.state().speed < 0.05


async def test_cancelled_request_stops_the_robot(server, backend, journal):
    async with Client(server) as c:
        with anyio.move_on_after(0.8):
            await c.call_tool("move", {"direction": "back", "distance": "medium"})
        assert backend.state().speed > 0.15
        t0 = time.monotonic()
        while backend.state().speed > 0.05 and time.monotonic() - t0 < 2:
            await anyio.sleep(0.02)
        stopped_s = time.monotonic() - t0
    assert stopped_s < 0.8, f"still walking {stopped_s:.2f} s after the cancel"
    t0 = time.monotonic()                                   # the worker lets go right after
    while backend.motion.locked() and time.monotonic() - t0 < 1.0:
        await anyio.sleep(0.02)
    assert not backend.motion.locked()
    last = [r for r in journal.recent(5) if r["tool"] == "move"][-1]
    assert last["outcome"] == "cancelled"


async def test_journal_has_every_call(journal):
    lines = [json.loads(l) for l in journal.path.read_text().splitlines()]
    tools = [l["tool"] for l in lines]
    assert tools.count("move") >= 7 and "turn" in tools and "stop" in tools
    for l in lines:
        assert {"seq", "ts", "tool", "args", "outcome", "latency_ms"} <= set(l)
    rejected = [l for l in lines if l.get("decision") == "rejected"]
    assert len(rejected) >= 4                                  # a move with a little room is shortened now
    for l in rejected:                                         # the reason is in the record
        assert any(not ch["ok"] for ch in l["checks"])
    done = [l for l in lines if l["tool"] == "move" and l.get("result", {}).get("status") == "done"]
    assert done and done[0]["pose_after"]["x"] > done[0]["pose_before"]["x"]
