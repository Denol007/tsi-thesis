#!/usr/bin/env python3
"""Go2 MuJoCo simulator with the NATIVE viewer window.

Must be run with mjpython on macOS: Apple requires the GUI to own the main
thread, and mujoco.viewer.launch_passive enforces that. The physics loop runs
here on the main thread; DDS I/O is the same bridge the containerised sim uses.

  mjpython go2_sim_native.py
"""
import os, sys, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))          # sim/  -> go2_sim, bridge
import numpy as np
import mujoco
import mujoco.viewer

from go2_sim import Go2Sim, add_sim_args, camera_size
from bridge import SimBridge


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=os.path.join(os.path.dirname(HERE), "model", "go2_apartment.xml"),
                    help="default: the apartment; model/go2_scene.xml is the open arena")
    ap.add_argument("--lidar", default="cpu", choices=["cpu", "none"])
    ap.add_argument("--show-lidar", action="store_true",
                    help="draw the live point cloud in the viewer")
    add_sim_args(ap)
    a = ap.parse_args()

    sim = Go2Sim(a.scene, lidar_backend=a.lidar, lidar_hz=a.lidar_hz,
                 move_timeout=a.move_timeout)
    bridge = SimBridge(sim, rate=a.rate, lidar_hz=a.lidar_hz, camera_size=camera_size(a))

    print(f"[sim] native viewer; dt={sim.dt}; lowstate {a.rate} Hz", flush=True)
    t0 = time.time(); last_report = t0
    # The viewer must NOT be synced every physics step: at dt=0.002 that is
    # 500 sync() calls/s, and rebuilding the point-cloud overlay that often drops
    # the sim to ~0.24x realtime. 60 Hz is plenty for a window.
    next_draw = 0.0
    draw_dt = 1.0 / 60.0

    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        viewer.cam.distance = 3.0
        viewer.cam.elevation = -20
        viewer.cam.azimuth = 130
        while viewer.is_running():
            bridge.step()
            st = sim.data.time

            wall_now = time.time()
            if wall_now >= next_draw:
                next_draw = wall_now + draw_dt
                pts = bridge.lidar_world
                if a.show_lidar and bridge.lidar_fresh and len(pts):
                    bridge.lidar_fresh = False
                    sc = viewer.user_scn
                    sc.ngeom = 0
                    step = max(1, len(pts) // 800)
                    rgba = np.array([0.2, 0.9, 1.0, 0.85], np.float32)
                    size = np.array([0.012, 0, 0])
                    eye = np.eye(3).flatten()
                    for p in pts[::step]:
                        if sc.ngeom >= sc.maxgeom:
                            break
                        mujoco.mjv_initGeom(sc.geoms[sc.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                            size, p.astype(np.float64), eye, rgba)
                        sc.ngeom += 1
                viewer.sync()

            lag = st - (time.time() - t0)
            if lag > 0:
                time.sleep(min(lag, 0.004))

            now = time.time()
            if now - last_report >= 5.0:
                print(bridge.status(now - t0), flush=True)
                last_report = now


if __name__ == "__main__":
    main()
