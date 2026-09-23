#!/usr/bin/env python3
"""MuJoCo 3D viewer driven entirely from the DDS bus.

Runs as its own container rather than inside go2_sim.py: software (osmesa)
rendering costs ~120 ms/frame, which would starve the 500 Hz physics loop.
Reconstructing the pose from DDS instead also proves the bus carries enough
state to redraw the robot -- base position + orientation from rt/sportmodestate,
joint angles from rt/lowstate.

Serves MJPEG at http://<host>:8081/stream.mjpg
"""
import os, sys, time, threading, argparse
os.environ.setdefault("MUJOCO_GL", "osmesa")
sys.path.insert(0, "/opt/go2/sim")
import numpy as np
import mujoco
from flask import Flask, Response

from go2_dds import participant, reader, U2M, LowState_, SportModeState_

app = Flask(__name__)
FRAME = {"jpg": None}
LOCK = threading.Lock()


def sim_thread(scene, width, height, fps, track):
    m = mujoco.MjModel.from_xml_path(scene)
    d = mujoco.MjData(m)
    kf = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "stand")
    if kf >= 0:
        mujoco.mj_resetDataKeyframe(m, d, kf)

    MJ = ["FL_hip","FL_thigh","FL_calf","FR_hip","FR_thigh","FR_calf",
          "RL_hip","RL_thigh","RL_calf","RR_hip","RR_thigh","RR_calf"]
    jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n+"_joint") for n in MJ]
    qadr = np.array([m.jnt_qposadr[j] for j in jid])

    dp = participant()
    r_low = reader(dp, "rt/lowstate", LowState_)
    r_sm  = reader(dp, "rt/sportmodestate", SportModeState_)

    renderer = mujoco.Renderer(m, height=height, width=width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance, cam.elevation, cam.azimuth = 2.8, -18.0, 130.0

    import io
    from PIL import Image
    period = 1.0 / fps
    last = 0.0
    az = 130.0
    while True:
        for s in r_low.take(N=50):
            # unitree motor index u -> mujoco joint index U2M[u] -> qpos address
            for u in range(12):
                d.qpos[qadr[U2M[u]]] = s.motor_state[u].q
            qt = s.imu_state.quaternion          # unitree order is w,x,y,z
            d.qpos[3:7] = [qt[0], qt[1], qt[2], qt[3]]
        for s in r_sm.take(N=20):
            d.qpos[0:3] = s.position[0:3]

        now = time.time()
        if now - last < period:
            time.sleep(0.003)
            continue
        last = now

        mujoco.mj_forward(m, d)
        if track:
            cam.lookat[:] = d.qpos[0:3]
            az = (az + 0.12) % 360.0
            cam.azimuth = az
        renderer.update_scene(d, camera=cam)
        img = renderer.render()
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=72)
        with LOCK:
            FRAME["jpg"] = buf.getvalue()


@app.get("/stream.mjpg")
def stream():
    def gen():
        boundary = b"--frame\r\n"
        while True:
            with LOCK:
                f = FRAME["jpg"]
            if f:
                yield boundary + b"Content-Type: image/jpeg\r\n\r\n" + f + b"\r\n"
            time.sleep(0.04)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.get("/")
def idx():
    return '<body style="margin:0;background:#111"><img src="/stream.mjpg" style="width:100%"></body>'


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="/opt/go2/sim/model/go2_scene.xml")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--no-track", action="store_true")
    a = ap.parse_args()
    threading.Thread(target=sim_thread,
                     args=(a.scene, a.width, a.height, a.fps, not a.no_track),
                     daemon=True).start()
    print(f"[viewer] MJPEG on :{a.port}/stream.mjpg  ({a.width}x{a.height} @ {a.fps} fps, osmesa)", flush=True)
    app.run(host="0.0.0.0", port=a.port, threaded=True)
