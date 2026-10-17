"""The `sport` RPC service: what unitree_sdk2py's SportClient calls.

API ids and parameter shapes are copied from unitree_sdk2py/go2/sport/
(sport_api.py, sport_client.py). Anything not listed answers
RPC_ERR_SERVER_API_NOT_IMPL (3203) -- including the flips, HandStand and the
Free* modes, which this gait cannot do and an agent has no business calling.
"""
import math

SERVICE = "sport"
VERSION = "1.0.0.1"

OK = 0

# Move limits: what THIS simulator's trot actually delivers, not the real
# robot's range, which is far wider. Measured over 4 s from a settled stand:
#   x  0.3 / 0.5 / 0.7 -> 0.30 / 0.51 / 0.65 m/s; 0.9 saturates at the same 0.65
#   y  0.3 -> 0.22 m/s, 7 deg roll; 0.5 -> 0.28 m/s, 10 deg roll and 25 deg yaw drift
# Commands beyond them are clamped, never rejected, as the real robot does.
MOVE_LIMITS = {"x": 0.7, "y": 0.3, "z": 1.0}          # m/s, m/s, rad/s
SPEED_LEVEL_SCALE = {-1: 0.5, 0: 1.0, 1: 1.0}

# Euler(): the body-pose range the pose controller holds (measured +-20 deg
# roll, +-21 deg pitch); yaw matches the stick mapping.
EULER_LIMITS = (0.35, 0.35, 0.40)                     # rad

# SportClient gait switches -> this sim's gait parameter sets (behaviors.py).
# They only change how the robot will walk; Move is what starts it walking.
GAITS = {
    1061: "ContinuousGait",   # StaticWalk
    1062: "RunGait",          # TrotRun
    1063: "EconomicGait",     # EconomicGait
    2045: "ContinuousGait",   # FreeWalk
}
CLASSIC_WALK = 2049           # ClassicWalk(flag)

MODES = {                     # api id -> behaviour handled by Go2Sim.trigger
    1001: "Damp",
    1002: "BalanceStand",
    1004: "StandUp",
    1005: "StandDown",
}
ANIMS = {
    1006: "RecoveryStand",
    1009: "Sit",
    1010: "RiseSit",
    1016: "Hello",
    1017: "Stretch",
    1022: "Dance1",
    1023: "Dance2",
    1029: "Scrape",
    1031: "FrontJump",
    1032: "FrontPounce",
    1036: "Heart",
}


def _clamp(v, lim):
    v = float(v)
    if not math.isfinite(v):
        raise ValueError(f"non-finite value {v}")
    return max(-lim, min(lim, v))


def _flag(p):
    v = p["data"]
    if not isinstance(v, bool):
        raise ValueError("data must be a bool")
    return v


def handlers(sim):
    """api_id -> fn(params) -> (code, payload) for RpcServer."""

    def behaviour(name, kind):
        def h(p):
            sim.trigger(name, kind)
            return OK, ""
        return h

    def gait(name):
        def h(p):
            sim.gait.set_gait(name)
            return OK, ""
        return h

    def move(p):
        s = SPEED_LEVEL_SCALE[sim.speed_level]
        vx = _clamp(p["x"], MOVE_LIMITS["x"] * s)
        vy = _clamp(p["y"], MOVE_LIMITS["y"] * s)
        vz = _clamp(p["z"], MOVE_LIMITS["z"] * s)
        sim.api_move(vx, vy, vz)
        return OK, ""

    def stop_move(p):
        sim.api_stop()
        return OK, ""

    def euler(p):
        rpy = tuple(_clamp(p[k], lim) for k, lim in zip("xyz", EULER_LIMITS))
        if sim.mode in ("stand", "walk"):
            sim.trigger("BalanceStand", "mode")
        if sim.mode == "pose":
            sim.gait.pose_rpy = rpy
        return OK, ""

    def pose(p):
        sim.trigger("Pose" if _flag(p) else "BalanceStand", "mode")
        return OK, ""

    def speed_level(p):
        lvl = int(p["data"])
        if lvl not in SPEED_LEVEL_SCALE:
            raise ValueError(f"speed level {lvl} not in -1/0/1")
        sim.speed_level = lvl
        return OK, ""

    def switch_joystick(p):
        sim.joystick = _flag(p)
        return OK, ""

    def classic_walk(p):
        sim.gait.set_gait("ContinuousGait")
        return OK, ""

    h = {
        1003: stop_move,
        1007: euler,
        1008: move,
        1015: speed_level,
        1027: switch_joystick,
        1028: pose,
        CLASSIC_WALK: classic_walk,
    }
    h.update({k: behaviour(v, "mode") for k, v in MODES.items()})
    h.update({k: behaviour(v, "anim") for k, v in ANIMS.items()})
    h.update({k: gait(v) for k, v in GAITS.items()})
    return h
