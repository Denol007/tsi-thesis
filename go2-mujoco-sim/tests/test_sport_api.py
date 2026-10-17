"""SportClient against the simulator, over DDS, with no simulator-specific code
on the client side."""
import math, time

from conftest import MOVE_TIMEOUT

BALANCE, LOCOMOTION, LIE, DAMP = 1, 3, 5, 7
NOT_IMPL, BAD_PARAM = 3203, 3204


def stand(sport, state):
    """Stand up and let the body settle; Move is ignored for 1 s after standing up."""
    assert sport.StandUp() == 0
    assert sport.BalanceStand() == 0
    state.wait(lambda m: m.mode == BALANCE and m.body_height > 0.25, 5, "standing")
    time.sleep(1.2)
    return state.msg


def walk(sport, vx, vy, vyaw, secs):
    """Move is fire-and-forget on the real robot too: keep it fed at 10 Hz."""
    t0 = time.time()
    while time.time() - t0 < secs:
        assert sport.Move(vx, vy, vyaw) == 0
        time.sleep(0.1)


def test_stand_up_and_down(sport, state):
    stand(sport, state)
    assert sport.StandDown() == 0
    state.wait(lambda m: m.mode == LIE and m.body_height < 0.15, 5, "lying down")
    assert sport.Damp() == 0
    state.wait(lambda m: m.mode == DAMP, 2, "damping")


def test_stands_level_on_four_feet(sport, state):
    """Regression: the stand used to hold one diagonal pair mid-swing, leaving
    the robot on three legs at 14 deg roll -- and the camera horizon tilted."""
    assert sport.StandUp() == 0
    state.wait(lambda m: m.mode == BALANCE and m.body_height > 0.25, 5, "standing")
    time.sleep(1.5)
    for when in ("after StandUp", "after StopMove"):
        m = state.msg
        roll, pitch = m.imu_state.rpy[0], m.imu_state.rpy[1]
        assert abs(roll) < 0.05 and abs(pitch) < 0.05, \
            f"{when}: roll {math.degrees(roll):.0f}, pitch {math.degrees(pitch):.0f} deg"
        assert min(m.foot_force) > 10, f"{when}: foot forces {list(m.foot_force)}"
        assert sport.BalanceStand() == 0
        time.sleep(1.5)
        walk(sport, 0.3, 0.0, 0.0, 1.0)
        assert sport.StopMove() == 0
        time.sleep(1.5)


def test_move_forward(sport, state):
    x0 = stand(sport, state).position[0]
    walk(sport, 0.5, 0.0, 0.0, 3.0)
    m = state.msg
    assert m.mode == LOCOMOTION
    assert m.position[0] - x0 > 1.0, f"walked only {m.position[0] - x0:.2f} m"
    assert abs(m.position[1]) < 0.3
    assert m.body_height > 0.25, "fell over"


def test_turn(sport, state):
    yaw0 = stand(sport, state).imu_state.rpy[2]
    walk(sport, 0.0, 0.0, 0.8, 2.0)
    turned = state.msg.imu_state.rpy[2] - yaw0
    assert 1.2 < turned < 1.9, f"0.8 rad/s for 2 s turned {math.degrees(turned):.0f} deg"


def test_move_ignored_while_settling(sport, state):
    """Right after standing up the body is still settling; walking off then flips it."""
    assert sport.StandUp() == 0
    state.wait(lambda m: m.mode == BALANCE and m.body_height > 0.25, 5, "standing")
    assert sport.Move(0.5, 0.0, 0.0) == 0
    time.sleep(0.3)
    assert state.msg.mode == BALANCE


def test_stop_move(sport, state):
    stand(sport, state)
    walk(sport, 0.5, 0.0, 0.0, 1.5)
    assert sport.StopMove() == 0
    state.wait(lambda m: m.mode == BALANCE and abs(m.velocity[0]) < 0.05, 2, "stopped")


def test_move_times_out(sport, state):
    """One Move and silence: the robot must stop by itself after move_timeout."""
    x0 = stand(sport, state).position[0]
    assert sport.Move(0.5, 0.0, 0.0) == 0
    state.wait(lambda m: m.mode == LOCOMOTION, 1, "walking")
    state.wait(lambda m: m.mode == BALANCE, MOVE_TIMEOUT + 1.0, "stopping on its own")
    time.sleep(1.0)
    m = state.msg
    assert abs(m.velocity[0]) < 0.05
    assert m.position[0] - x0 < 1.0


def test_move_clamped(sport, state):
    stand(sport, state)
    walk(sport, 5.0, 0.0, 0.0, 2.5)
    m = state.msg
    assert m.velocity[0] < 0.85, f"5 m/s request ran at {m.velocity[0]:.2f} m/s"
    assert m.body_height > 0.25, "fell over"


def test_move_ignored_while_lying(sport, state):
    """Lying down, a Move must not get the robot walking."""
    m0 = state.msg
    walk(sport, 0.5, 0.0, 0.0, 1.0)
    m = state.msg
    assert m.mode == DAMP
    assert abs(m.position[0] - m0.position[0]) < 0.05


def test_euler(sport, state):
    stand(sport, state)
    assert sport.Euler(0.0, 0.25, 0.0) == 0
    time.sleep(1.5)
    pitch = state.msg.imu_state.rpy[1]
    assert 0.12 < pitch < 0.4, f"pitch {math.degrees(pitch):.0f} deg"
    assert sport.Euler(0.0, 2.0, 0.0) == 0           # far out of range: clamped
    time.sleep(1.5)
    assert state.msg.imu_state.rpy[1] < 0.45
    assert state.msg.body_height > 0.2, "fell over"


def test_animation_reports_progress(sport, state):
    stand(sport, state)
    assert sport.Hello() == 0
    state.wait(lambda m: 0.2 < m.progress < 1.0, 2, "Hello in progress")
    state.wait(lambda m: m.mode == BALANCE and m.progress == 0.0, 4, "Hello to finish")


def test_bad_parameter(sport, state):
    assert sport.Euler(float("nan"), 0.0, 0.0) == BAD_PARAM
    assert sport.SpeedLevel(7) == BAD_PARAM


def test_not_implemented(sport, state):
    assert sport.FrontFlip() == NOT_IMPL
    assert sport.BackFlip() == NOT_IMPL
    assert sport.HandStand(True) == NOT_IMPL
