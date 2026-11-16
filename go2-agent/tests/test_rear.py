"""The real Go2's LiDAR does not see behind the body: nothing seen there is not free."""
import math
import time
from types import SimpleNamespace

import numpy as np

from go2agent.backend.go2 import Go2Backend, RobotState
from go2agent.safety import SafetyGate
from go2agent.world import World

WORLD = World([], {"area": {"x": [-10, 10], "y": [-10, 10]}})
NONE = np.zeros((0, 3), dtype=np.float32)


def standing(x=0.0, y=0.0, yaw=0.0):
    return RobotState(True, "idle", True, x, y, yaw, 0.32, 0.0, 0.0)


def test_a_blind_rear_allows_one_step_back():
    gate = SafetyGate(WORLD)
    assert gate.check_move(standing(), NONE, 0.05, False, "back", 2.5).allowed      # a LiDAR that sees all round
    gate.rear_blind = True
    d = gate.check_move(standing(), NONE, 0.05, False, "back", 2.5)
    assert not d.allowed and "does not see behind" in d.reason
    assert gate.check_move(standing(), NONE, 0.05, False, "back", 0.3).allowed
    assert gate.check_move(standing(), NONE, 0.05, False, "forward", 2.5).allowed   # ahead it does see


def test_what_was_seen_ahead_is_remembered_behind():
    """A table leg 0.6 m ahead; the robot turns round; the leg is now behind and out of view,
    and still in the way of a step back."""
    b = Go2Backend(rear_blind=True)
    b._sm = SimpleNamespace(position=[0.0, 0.0, 0.32], body_height=0.32,
                            imu_state=SimpleNamespace(rpy=[0.0, 0.0, 0.0]))
    leg = np.array([[0.78 + 0.01 * i, 0.0, 0.2] for i in range(5)], dtype=np.float32)   # odom
    for _ in range(3):                                             # seen in three clouds: it is there
        b._remember(leg, time.monotonic())
    assert len(b._behind(standing(yaw=0.0))) == 0                  # ahead: the live cloud's business
    old = b._behind(standing(yaw=180.0))
    assert len(old) and math.isclose(float(old[:, 0].max()), -0.78, abs_tol=0.03)
    gate = SafetyGate(WORLD)
    gate.rear_blind = True
    d = gate.check_move(standing(yaw=180.0), old, 0.05, False, "back", 0.3)
    assert not d.allowed and "free back" in d.reason               # 0.78 - 0.32 rear = 0.46 < 0.3 + 0.35


def test_memory_forgets_where_the_robot_has_been_and_what_it_saw_once():
    b = Go2Backend(rear_blind=True)
    sm = SimpleNamespace(position=[0.0, 0.0, 0.32], body_height=0.32, imu_state=SimpleNamespace(rpy=[0.0, 0.0, 0.0]))
    b._sm = sm
    thing = np.array([[1.0 + 0.01 * i, 0.0, 0.2] for i in range(5)], dtype=np.float32)
    once = np.array([[0.0, 1.5, 0.2]], dtype=np.float32)
    for _ in range(3):
        b._remember(thing, time.monotonic())
    b._remember(once, time.monotonic())                            # a passer-by: one cloud only
    assert len(b._behind(standing(x=2.5, yaw=0.0)))                # seen from beyond it: it is behind
    seen = b._behind(standing(x=0.0, y=0.0, yaw=-90.0))            # facing -y: the passer-by spot is behind
    assert len(seen) == 0                                          # ... and was never kept
    sm.position = [1.0, 0.0, 0.32]                                 # the robot now stands where the thing was
    b._remember(np.zeros((0, 3), dtype=np.float32), time.monotonic())
    assert len(b._behind(standing(x=2.5, yaw=0.0))) == 0           # nothing can be there: forgotten
