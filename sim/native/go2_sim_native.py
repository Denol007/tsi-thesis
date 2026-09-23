#!/usr/bin/env python3
"""Go2 MuJoCo simulator with the NATIVE viewer window.

Must be run with mjpython on macOS: Apple requires the GUI to own the main
thread, and mujoco.viewer.launch_passive enforces that. The physics loop runs
here on the main thread; DDS I/O is the same bridge the containerised sim uses.

  mjpython go2_sim_native.py
"""
import os, sys, time, math, argparse, threading
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))          # sim/  -> go2_dds, go2_sim
import numpy as np
import mujoco
import mujoco.viewer

from go2_dds import (participant, writer, reader, U2M, KEYS,
                     zero_motor_state, zero_bms, quat_to_rpy, make_pointcloud,
                     empty_path, RELIABLE,
                     LowState_, LowCmd_, SportModeState_, IMUState_,
                     WirelessController_, TimeSpec_, Imu_, Header_, Time_,
                     Quaternion_, Vector3_, PointCloud2_)
from go2_sim import Go2Sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=os.path.join(os.path.dirname(HERE), "model", "go2_scene.xml"))
    ap.add_argument("--lidar", default="cpu", choices=["cpu", "none"])
    ap.add_argument("--lidar-hz", type=float, default=15.0)
    ap.add_argument("--rate", type=float, default=500.0)
    ap.add_argument("--show-lidar", action="store_true",
                    help="draw the live point cloud in the viewer")
    a = ap.parse_args()

    sim = Go2Sim(a.scene, lidar_backend=a.lidar, lidar_hz=a.lidar_hz)
    dp = participant()
    w_low   = writer(dp, "rt/lowstate", LowState_)
    w_sport = writer(dp, "rt/sportmodestate", SportModeState_)
    w_imu   = writer(dp, "rt/utlidar/imu", Imu_)
    w_cloud = writer(dp, "rt/utlidar/cloud", PointCloud2_)
    r_cmd   = reader(dp, "rt/lowcmd", LowCmd_)
    r_rc    = reader(dp, "rt/wirelesscontroller", WirelessController_, qos=RELIABLE)

    print(f"[sim] native viewer; dt={sim.dt}; lowstate {a.rate} Hz", flush=True)
    pub_dt = 1.0 / a.rate
    next_pub = next_imu = next_lidar = 0.0
    last_pts = np.zeros((0, 3), dtype=np.float32)
    t0 = time.time(); n_low = n_cloud = 0; last_report = t0
    # The viewer must NOT be synced every physics step: at dt=0.002 that is
    # 500 sync() calls/s, and rebuilding the point-cloud overlay that often drops
    # the sim to ~0.24x realtime. 60 Hz is plenty for a window.
    next_draw = 0.0
    draw_dt = 1.0 / 60.0
    overlay_dirty = False

    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        viewer.cam.distance = 3.0
        viewer.cam.elevation = -20
        viewer.cam.azimuth = 130
        while viewer.is_running():
            mujoco.mj_step(sim.model, sim.data)
            sim.tick += 1

            for s in r_rc.take(N=10):
                sim.on_rc(s)
            for s in r_cmd.take(N=10):
                sim.ext_cmd = s; sim.ext_cmd_t = time.time()
            sim.apply_control()
            st = sim.data.time

            if st >= next_pub:
                next_pub = st + pub_dt
                w_low.write(sim.low_state())
                w_sport.write(sim.sport_state())
                n_low += 1

            if st >= next_imu:
                next_imu = st + 1/200.0
                q = sim.s("imu_quat"); g = sim.s("imu_gyro"); ac = sim.s("imu_acc")
                w_imu.write(Imu_(
                    header=Header_(stamp=Time_(sec=int(st), nanosec=int((st % 1)*1e9)),
                                   frame_id="utlidar_imu"),
                    orientation=Quaternion_(x=float(q[1]), y=float(q[2]), z=float(q[3]), w=float(q[0])),
                    orientation_covariance=[0.0]*9,
                    angular_velocity=Vector3_(x=float(g[0]), y=float(g[1]), z=float(g[2])),
                    angular_velocity_covariance=[0.0]*9,
                    linear_acceleration=Vector3_(x=float(ac[0]), y=float(ac[1]), z=float(ac[2])),
                    linear_acceleration_covariance=[0.0]*9))

            if sim.lidar is not None and st >= next_lidar:
                next_lidar = st + 1.0/a.lidar_hz
                try:
                    sim.lidar.trace_rays(sim.data, sim.rays_theta, sim.rays_phi)
                    pts = np.asarray(sim.lidar.get_hit_points(), dtype=np.float32)
                    if pts.ndim == 2 and pts.shape[0] == 3:
                        pts = pts.T
                    dist = np.asarray(sim.lidar.get_distances()).ravel()
                    good = np.isfinite(pts).all(1) & (dist > 0.15) & (dist < 29.9)
                    world = pts[good]
                    R = sim.lidar.sensor_rotation; o = sim.lidar.sensor_position
                    local = ((world - o) @ R).astype(np.float32)
                    w_cloud.write(make_pointcloud(local, "utlidar_lidar",
                                                  int(st), int((st % 1)*1e9)))
                    last_pts = world
                    overlay_dirty = True
                    n_cloud += 1
                except Exception as e:
                    print(f"[sim] lidar off: {e}", flush=True); sim.lidar = None

            wall_now = time.time()
            if wall_now >= next_draw:
                next_draw = wall_now + draw_dt
                if a.show_lidar and overlay_dirty and len(last_pts):
                    overlay_dirty = False
                    sc = viewer.user_scn
                    sc.ngeom = 0
                    step = max(1, len(last_pts) // 800)
                    rgba = np.array([0.2, 0.9, 1.0, 0.85], np.float32)
                    size = np.array([0.012, 0, 0])
                    eye = np.eye(3).flatten()
                    for p in last_pts[::step]:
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
                wall = now - t0
                print(f"[sim] t={st:7.1f}s rtf={st/wall:4.2f} mode={sim.mode:5s} "
                      f"lowstate={n_low/wall:6.1f}Hz cloud={n_cloud/wall:5.1f}Hz "
                      f"z={sim.data.qpos[2]:.3f}m", flush=True)
                last_report = now


if __name__ == "__main__":
    main()
