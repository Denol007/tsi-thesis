"""The apartment world: layout sanity, what the camera can see from each
waypoint, and a walk through it over DDS."""
import json, math, time

import mujoco
import numpy as np
import pytest

from conftest import ROOT
from test_sport_api import stand, walk

MODEL = ROOT / "sim" / "model"
SCENE = MODEL / "go2_apartment.xml"
WAYPOINTS = json.loads((MODEL / "go2_apartment.waypoints.json").read_text())
TRUTH = json.loads((MODEL / "go2_apartment.groundtruth.json").read_text())

# What a mission can rely on finding from each waypoint. Checked by rendering
# the front camera's segmentation, not by eye. The alarm clock (on the
# nightstand) and the flower pot (far corner) are in view but too small to
# count; finding those takes getting closer.
VISIBLE = {
    "shoe_rack":    {"sneakers"},
    "sofa":         {"laptop", "mug", "backpack"},
    "door_living":  {"laptop", "toy_dino"},
    "door_bedroom": {"teddy_bear", "red_boot"},
    "bedroom":      {"teddy_bear"},
    "bathroom":     {"towel"},
    "kitchen":      {"dog_bowl"},
}
CLEARANCE = 0.40     # free radius around a waypoint: the Go2 turning in place


@pytest.fixture(scope="module")
def world():
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    return m, mujoco.MjData(m)


def place(m, d, x, y, yaw_deg):
    mujoco.mj_resetDataKeyframe(m, d, 0)
    d.qpos[0], d.qpos[1] = x, y
    a = math.radians(yaw_deg) / 2
    d.qpos[3:7] = [math.cos(a), 0, 0, math.sin(a)]
    mujoco.mj_forward(m, d)


def robot_bodies(m):
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    return {b for b in range(m.nbody) if b == base or m.body_rootid[b] == base}


def test_waypoints_are_in_their_room_and_clear(world):
    m, d = world
    place(m, d, 0, 0, 0)
    group0 = np.array([1, 0, 0, 0, 0, 0], np.uint8)
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    gid = np.zeros(1, np.int32)
    for w in WAYPOINTS["waypoints"]:
        r = WAYPOINTS["rooms"][w["room"]]
        assert r["x"][0] <= w["x"] <= r["x"][1] and r["y"][0] <= w["y"] <= r["y"][1], \
            f"{w['name']} is not inside {w['room']}"
        for z in (0.1, 0.3):
            for k in range(24):
                a = 2 * math.pi * k / 24
                dist = mujoco.mj_ray(m, d, np.array([w["x"], w["y"], z]),
                                     np.array([math.cos(a), math.sin(a), 0.0]),
                                     group0, 1, base, gid)
                assert dist < 0 or dist > CLEARANCE, (
                    f"{w['name']}: {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid[0])} "
                    f"only {dist:.2f} m away at z={z}, bearing {math.degrees(a):.0f} deg")


def test_objects_are_in_rooms(world):
    for k, o in TRUTH["objects"].items():
        assert o["room"] in WAYPOINTS["rooms"], f"{k} at ({o['x']}, {o['y']}) is in no room"


def test_spawn_touches_only_the_floor(world):
    """The robot starts standing at the origin; only its feet may be in contact."""
    m, d = world
    place(m, d, 0, 0, 0)
    mine = robot_bodies(m)
    feet = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f) for f in ("FR", "FL", "RR", "RL")}
    for c in d.contact[:d.ncon]:
        g = {c.geom1, c.geom2}
        if {m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]} & mine:
            assert g & feet, "robot body in contact with the world at spawn: " + ", ".join(
                str(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i)) for i in g)


@pytest.mark.parametrize("wp", sorted(VISIBLE))
def test_camera_sees_objects_from_waypoint(world, wp):
    m, d = world
    w = next(x for x in WAYPOINTS["waypoints"] if x["name"] == wp)
    place(m, d, w["x"], w["y"], w["yaw"])
    r = mujoco.Renderer(m, 360, 640)
    r.enable_segmentation_rendering()
    r.update_scene(d, camera="front_camera")
    seg = r.render()[..., 0]
    r.close()
    seen = {}
    for key in TRUTH["objects"]:
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"obj_{key}")
        px = int((seg == g).sum())
        if px >= 150:                      # ~0.07 % of the frame: a VLM-sized blob
            seen[key] = px
    missing = VISIBLE[wp] - set(seen)
    assert not missing, f"from {wp} the camera does not see {missing}; it sees {seen}"


@pytest.mark.sim(scene="go2_apartment.xml")
def test_walk_from_hallway_into_living_room(sport, video, state):
    """Spawn in the hallway facing the opening; walk straight through it."""
    stand(sport, state)
    walk(sport, 0.5, 0.0, 0.0, 6.0)
    assert sport.StopMove() == 0
    m = state.wait(lambda m: abs(m.velocity[0]) < 0.05, 3, "stopping")
    assert m.position[0] > 2.8, f"stopped at x={m.position[0]:.2f}, short of the living room"
    assert m.body_height > 0.25, "fell over"
    code, data = video.GetImageSample()
    assert code == 0 and len(data) > 10000
