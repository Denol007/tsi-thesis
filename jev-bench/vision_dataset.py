#!/usr/bin/env python3
"""Labelled front-camera frames from the simulator's apartment, for the Jev
vision bench (vision.py).

The labels cost nothing: MuJoCo's segmentation render says, for every object,
how many pixels of it are in the frame and where. Run with the simulator's
environment (it needs mujoco + Pillow):

  MUJOCO_GL=cgl ../go2-mujoco-sim/native/venv/bin/python vision_dataset.py [N]

Writes data/vision/frame_NNN.jpg (1280x720) and data/vision/labels.jsonl.
Deterministic for a given N (seeded).
"""
import json, math, random, sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "go2-mujoco-sim" / "sim" / "model"
OUT = HERE / "data" / "vision"
W, H = 1280, 720
CLEARANCE = 0.30


def main(n):
    m = mujoco.MjModel.from_xml_path(str(MODEL / "go2_apartment.xml"))
    d = mujoco.MjData(m)
    meta = json.loads((MODEL / "go2_apartment.waypoints.json").read_text())
    truth = json.loads((MODEL / "go2_apartment.groundtruth.json").read_text())["objects"]
    rooms = meta["rooms"]
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "front_camera")
    body_of = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"obj_{k}"): k for k in truth}
    geom_obj = np.full(m.ngeom + 1, -1, dtype=int)          # geom id -> object index
    keys = list(truth)
    for g in range(m.ngeom):
        k = body_of.get(int(m.geom_bodyid[g]))
        if k is not None:
            geom_obj[g] = keys.index(k)

    rgb = mujoco.Renderer(m, H, W)
    seg = mujoco.Renderer(m, H, W)
    seg.enable_segmentation_rendering()
    rng = random.Random(1018)
    group0 = np.array([1, 0, 0, 0, 0, 0], np.uint8)
    gid = np.zeros(1, np.int32)

    def room_at(x, y):
        return next((r for r, b in rooms.items()
                     if b["x"][0] <= x <= b["x"][1] and b["y"][0] <= y <= b["y"][1]), None)

    def clear(x, y):
        mujoco.mj_resetDataKeyframe(m, d, 0)
        d.qpos[0], d.qpos[1] = x, y
        mujoco.mj_forward(m, d)
        for z in (0.1, 0.3):
            for k in range(16):
                a = 2 * math.pi * k / 16
                dist = mujoco.mj_ray(m, d, np.array([x, y, z]), np.array([math.cos(a), math.sin(a), 0.0]),
                                     group0, 1, base, gid)
                if 0 <= dist < CLEARANCE:
                    return False
        return True

    OUT.mkdir(parents=True, exist_ok=True)
    rows, tries = [], 0
    while len(rows) < n and tries < 50 * n:
        tries += 1
        if rng.random() < 0.7:                                    # look roughly at an object
            key = rng.choice(keys)
            o = truth[key]
            dist, ang = rng.uniform(0.8, 3.0), rng.uniform(0, 2 * math.pi)
            x, y = o["x"] + dist * math.cos(ang), o["y"] + dist * math.sin(ang)
            yaw = math.atan2(o["y"] - y, o["x"] - x) + math.radians(rng.uniform(-35, 35))
            kind = f"aim:{key}"
        else:                                                     # anywhere, any heading
            r = rooms[rng.choice(list(rooms))]
            x, y = rng.uniform(*r["x"]), rng.uniform(*r["y"])
            yaw, kind = rng.uniform(-math.pi, math.pi), "random"
        if room_at(x, y) is None or not clear(x, y):
            continue
        mujoco.mj_resetDataKeyframe(m, d, 0)
        d.qpos[0], d.qpos[1] = x, y
        d.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        mujoco.mj_forward(m, d)

        rgb.update_scene(d, camera="front_camera")
        img = rgb.render()
        seg.update_scene(d, camera="front_camera")
        ids = seg.render()[..., 0]
        obj = geom_obj[np.where(ids >= 0, ids, m.ngeom)]

        cx, cy = d.cam_xpos[cam][0], d.cam_xpos[cam][1]
        labels = {}
        for i, key in enumerate(keys):
            mask = obj == i
            px = int(mask.sum())
            lab = {"px": px, "dist_m": round(math.hypot(truth[key]["x"] - cx, truth[key]["y"] - cy), 3)}
            if px:
                rr, cc = np.nonzero(mask)
                lab["box"] = {"left": cc.min() / W, "right": (cc.max() + 1) / W,
                              "top": rr.min() / H, "bottom": (rr.max() + 1) / H}
            labels[key] = lab

        i = len(rows)
        name = f"frame_{i:03d}.jpg"
        Image.fromarray(img).save(OUT / name, "JPEG", quality=90)
        rows.append({"frame": name, "kind": kind, "room": room_at(x, y),
                     "pose": {"x": round(x, 3), "y": round(y, 3), "yaw_deg": round(math.degrees(yaw), 1)},
                     "objects": labels})

    with open(OUT / "labels.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    vis = sum(1 for r in rows for o in r["objects"].values() if o["px"] >= 600)
    print(f"{len(rows)} frames -> {OUT}  ({vis} object sightings of >= 600 px, {tries} poses tried)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 240)
