"""L2 rules and geometry on their own, without the simulator."""
import json
import math

import numpy as np

from go2agent import geometry as geo
from go2agent.backend.go2 import RobotState
from go2agent.safety import Journal, RateLimit, SafetyGate
from go2agent.world import World

WORLD = World([], {"a": {"x": [0.0, 4.0], "y": [-1.0, 1.0]},
                   "b": {"x": [4.0, 6.0], "y": [-1.0, 3.0]}})


def standing(x=1.0, y=0.0, yaw=0.0, **kw):
    s = dict(connected=True, mode="balance_stand", standing=True, x=x, y=y, yaw_deg=yaw,
             body_height=0.32, speed=0.0, age_s=0.01)
    s.update(kw)
    return RobotState(**s)


NOTHING = np.zeros((0, 2), dtype=np.float32)


def test_clearance_sees_only_the_swept_corridor():
    pts = np.array([[2.0, 0.0],      # dead ahead
                    [1.0, 0.5],      # ahead but off to the left, outside the body's width
                    [-0.8, 0.1],     # behind
                    [0.1, 0.9]],     # to the left
                   dtype=np.float32)
    assert math.isclose(geo.clearance(pts, "forward"), 2.0 - geo.FRONT, abs_tol=1e-6)
    assert math.isclose(geo.clearance(pts, "back"), 0.8 - geo.REAR, abs_tol=1e-6)
    assert math.isclose(geo.clearance(pts, "left"), 0.9 - geo.SIDE, abs_tol=1e-6)
    assert geo.clearance(pts, "right") == math.inf
    beside = np.array([[0.09, -0.21]], dtype=np.float32)       # a shoe the body walks past
    assert geo.clearance(beside, "forward") == math.inf
    assert geo.clearance(beside, "back") == math.inf
    assert math.isclose(geo.clearance(beside, "right"), 0.21 - geo.SIDE, abs_tol=1e-6)
    assert math.isclose(geo.turn_clearance(pts), math.hypot(0.8, 0.1), abs_tol=1e-6)


def test_move_inside_the_map_with_room_passes():
    d = SafetyGate(WORLD).check_move(standing(), NOTHING, 0.05, False, "forward", 2.5)
    assert d.allowed, d.reason
    assert [c.rule for c in d.checks] == ["connected", "standing", "one_at_a_time", "geofence",
                                          "lidar_fresh", "path_clear", "rate_limit"]


def test_geofence_follows_the_rooms_and_the_heading():
    gate = SafetyGate(WORLD)
    # Facing +y at x=1: room a ends at y=1 -> out of the apartment.
    d = gate.check_move(standing(yaw=90), NOTHING, 0.05, False, "forward", 1.0)
    assert not d.allowed and "leaves the apartment" in d.reason
    # Facing +y at x=5: room b goes on to y=3 -> fine.
    assert gate.check_move(standing(x=5, yaw=90), NOTHING, 0.05, False, "forward", 1.0).allowed
    # Sideways counts too: left of a robot facing +x is +y.
    d = gate.check_move(standing(), NOTHING, 0.05, False, "left", 1.0)
    assert not d.allowed and d.checks[3].rule == "geofence"


def test_no_go_zone_blocks_the_path_through_it():
    gate = SafetyGate(WORLD, no_go=[{"name": "stairs", "x": [2.0, 2.4], "y": [-1.0, 1.0]}])
    d = gate.check_move(standing(), NOTHING, 0.05, False, "forward", 2.5)
    assert not d.allowed and "no-go zone 'stairs'" in d.reason
    assert gate.check_move(standing(), NOTHING, 0.05, False, "forward", 0.3).allowed


def test_lidar_rules():
    gate = SafetyGate(WORLD)
    wall = np.array([[1.5, 0.0]], dtype=np.float32)            # 1.12 m from the nose
    d = gate.check_move(standing(), wall, 0.05, False, "forward", 1.0)
    assert not d.allowed and d.reason.startswith("only 1.12 m free forward")
    assert gate.check_move(standing(), wall, 0.05, False, "forward", 0.3).allowed
    assert gate.check_move(standing(x=2.0), wall, 0.05, False, "back", 1.0).allowed
    d = gate.check_move(standing(), NOTHING, 2.0, False, "forward", 0.3)
    assert not d.allowed and "LiDAR" in d.reason                # stale cloud: no motion
    d = gate.check_turn(standing(), np.array([[0.3, 0.2]], dtype=np.float32), 0.05, False)
    assert not d.allowed and "turning in place" in d.reason
    shoe = np.array([[0.33, 0.2, 0.08]], dtype=np.float32)       # low: only the feet matter
    assert gate.check_turn(standing(), shoe, 0.05, False).allowed
    box = np.array([[0.33, 0.2, 0.3]], dtype=np.float32)
    d = gate.check_turn(standing(), box, 0.05, False)
    assert not d.allowed and "turning in place" in d.reason


def test_state_rules_come_first():
    gate = SafetyGate(WORLD)
    d = gate.check_move(standing(standing=False, mode="lying"), NOTHING, 0.05, False, "forward", 0.3)
    assert d.reason.startswith("the robot is not standing")
    d = gate.check_move(standing(), NOTHING, 0.05, True, "forward", 0.3)
    assert d.reason.startswith("another motion command")
    d = gate.check_move(standing(connected=False, age_s=3.0), NOTHING, 0.05, False, "forward", 0.3)
    assert d.reason.startswith("no robot state")


def test_rate_limit_counts_only_allowed_calls():
    now = [0.0]
    gate = SafetyGate(WORLD, rate=RateLimit(3, 10.0, clock=lambda: now[0]))
    for _ in range(5):                                         # rejected calls are free
        gate.check_move(standing(standing=False), NOTHING, 0.05, False, "forward", 0.3)
    for _ in range(3):
        assert gate.check_move(standing(), NOTHING, 0.05, False, "forward", 0.3).allowed
    d = gate.check_move(standing(), NOTHING, 0.05, False, "forward", 0.3)
    assert not d.allowed and d.checks[-1].rule == "rate_limit"
    now[0] = 10.5                                              # the window moves on
    assert gate.check_move(standing(), NOTHING, 0.05, False, "forward", 0.3).allowed


def test_journal_writes_every_call_even_failing_ones(tmp_path):
    j = Journal(tmp_path / "j.jsonl")
    with j.call("move", {"direction": "forward"}) as rec:
        rec["decision"] = "pass"
    try:
        with j.call("capture", {}):
            raise RuntimeError("camera gone")
    except RuntimeError:
        pass
    lines = [json.loads(l) for l in (tmp_path / "j.jsonl").read_text().splitlines()]
    assert [(l["seq"], l["tool"], l["outcome"]) for l in lines] == [(1, "move", "ok"),
                                                                    (2, "capture", "error")]
    assert lines[1]["error"] == "RuntimeError: camera gone"
    assert all("latency_ms" in l and "ts" in l for l in lines)
    assert j.recent(1)[0]["tool"] == "capture"
