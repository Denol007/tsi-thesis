"""DDS I/O around a Go2Sim -- everything the containerised and the native
entrypoints share.

One physics step = `step()`: advance MuJoCo, take inbound traffic (RC, lowcmd,
RPC requests), apply control, publish whatever is due. The entrypoints only add
their own pacing and, for the native one, the viewer.
"""
import numpy as np
import mujoco

from go2_dds import (participant, writer, reader, take, make_pointcloud, tf_msg, RELIABLE,
                     LowState_, LowCmd_, SportModeState_, WirelessController_,
                     Imu_, Header_, Time_, Quaternion_, Vector3_, PointCloud2_, TFMessage_)
from rpc import RpcServer
import sport_api
import video_api


class SimBridge:
    def __init__(self, sim, rate=500.0, lidar_hz=15.0, camera_size=(1280, 720)):
        self.sim = sim
        self.dp = dp = participant()
        self.w_low   = writer(dp, "rt/lowstate", LowState_)
        self.w_sport = writer(dp, "rt/sportmodestate", SportModeState_)
        self.w_imu   = writer(dp, "rt/utlidar/imu", Imu_)
        self.w_cloud = writer(dp, "rt/utlidar/cloud", PointCloud2_)
        # RViz's tf2 listener subscribes RELIABLE; a best-effort writer is
        # QoS-incompatible and it silently receives nothing.
        self.w_tf    = writer(dp, "rt/tf", TFMessage_, qos=RELIABLE)
        self.r_cmd   = reader(dp, "rt/lowcmd", LowCmd_)
        self.r_rc    = reader(dp, "rt/wirelesscontroller", WirelessController_, qos=RELIABLE)
        self.camera = video_api.FrontCamera(sim, *camera_size)
        self.services = [
            RpcServer(dp, sport_api.SERVICE, sport_api.VERSION, sport_api.handlers(sim)),
            RpcServer(dp, video_api.SERVICE, video_api.VERSION, video_api.handlers(self.camera)),
        ]

        self.pub_dt = 1.0 / rate
        self.lidar_dt = 1.0 / lidar_hz
        self.next_pub = self.next_tf = self.next_imu = self.next_lidar = 0.0
        self.n_low = self.n_cloud = 0
        self.lidar_world = np.zeros((0, 3), dtype=np.float32)   # last frame, world coords
        self.lidar_fresh = False

    # ------------------------------------------------------------------ step
    def step(self):
        sim = self.sim
        mujoco.mj_step(sim.model, sim.data)
        sim.tick += 1
        for s in take(self.r_rc):
            sim.on_rc(s)
        for s in take(self.r_cmd):
            sim.on_lowcmd(s)
        for svc in self.services:
            svc.pump()
        sim.apply_control()
        self.publish(sim.data.time)

    def publish(self, st):
        sim = self.sim
        stamp = Time_(sec=int(st), nanosec=int((st % 1)*1e9))

        if st >= self.next_pub:
            self.next_pub = st + self.pub_dt
            self.w_low.write(sim.low_state())
            self.w_sport.write(sim.sport_state())
            self.n_low += 1

        if st >= self.next_tf:
            self.next_tf = st + 1/50.0
            self.w_tf.write(tf_msg(stamp.sec, stamp.nanosec, [
                ("odom", "base_link", sim.data.qpos[0:3], sim.data.qpos[3:7]),
                ("base_link", "utlidar_lidar", (0.19, 0.0, 0.06), (1.0, 0.0, 0.0, 0.0)),
                ("base_link", "utlidar_imu",   (0.19, 0.0, 0.06), (1.0, 0.0, 0.0, 0.0)),
            ]))

        if st >= self.next_imu:
            self.next_imu = st + 1/200.0
            q = sim.s("imu_quat"); g = sim.s("imu_gyro"); ac = sim.s("imu_acc")
            self.w_imu.write(Imu_(
                header=Header_(stamp=stamp, frame_id="utlidar_imu"),
                orientation=Quaternion_(x=float(q[1]), y=float(q[2]), z=float(q[3]), w=float(q[0])),
                orientation_covariance=[0.0]*9,
                angular_velocity=Vector3_(x=float(g[0]), y=float(g[1]), z=float(g[2])),
                angular_velocity_covariance=[0.0]*9,
                linear_acceleration=Vector3_(x=float(ac[0]), y=float(ac[1]), z=float(ac[2])),
                linear_acceleration_covariance=[0.0]*9))

        if sim.lidar is not None and st >= self.next_lidar:
            self.next_lidar = st + self.lidar_dt
            try:
                sim.lidar.trace_rays(sim.data, sim.rays_theta, sim.rays_phi)
                pts = np.asarray(sim.lidar.get_hit_points(), dtype=np.float32)
                if pts.ndim == 2 and pts.shape[0] == 3:
                    pts = pts.T
                # mj_multiRay returns -1 for "no hit", so filter on distance,
                # not on the point's norm.
                dist = np.asarray(sim.lidar.get_distances()).ravel()
                good = np.isfinite(pts).all(1) & (dist > 0.15) & (dist < 29.9)
                # MuJoCo-LiDAR's hit points are already in the SENSOR frame
                # (core_cpu: local ray direction * distance), which is what
                # utlidar_lidar means. They used to be treated as world points
                # and pushed through the inverse pose a second time, which
                # shifted the whole cloud ~0.4 m down and 0.2 m back, and
                # skewed it further once the robot moved or turned.
                local = pts[good].astype(np.float32)
                self.w_cloud.write(make_pointcloud(local, "utlidar_lidar",
                                                   stamp.sec, stamp.nanosec))
                # world copy for the native viewer's overlay
                R = sim.lidar.sensor_rotation
                o = sim.lidar.sensor_position
                world = local @ R.T + o
                self.lidar_world = world
                self.lidar_fresh = True
                self.n_cloud += 1
            except Exception as e:
                print(f"[sim] lidar off: {e}", flush=True)
                sim.lidar = None

    # ---------------------------------------------------------------- report
    def status(self, wall):
        sim = self.sim
        st = sim.data.time
        nreq = sum(s.n_req for s in self.services)
        return (f"[sim] t={st:7.1f}s  rtf={st/wall:4.2f}  mode={sim.mode:5s}  "
                f"lowstate={self.n_low/wall:6.1f} Hz  cloud={self.n_cloud/wall:5.1f} Hz  "
                f"rpc={nreq}  frames={self.camera.n_frames}  z={sim.data.qpos[2]:.3f}m")
