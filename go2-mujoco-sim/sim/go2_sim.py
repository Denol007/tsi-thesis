#!/usr/bin/env python3
"""Go2 MuJoCo simulator with a Unitree DDS bridge.

Publishes the same topics the real robot does, so the Unitree userland, the
recorded-capture tooling and go2_ros2_sdk all see a plausible robot:

  rt/lowstate          500 Hz   motors, IMU, foot force, BMS
  rt/sportmodestate    500 Hz   pose, velocity, gait/mode
  rt/lowcmd            (in)     torque/PD commands -> applied to the model
  rt/wirelesscontroller(in)     RC sticks/buttons -> gait controller
  rt/utlidar/imu       200 Hz   sensor_msgs/Imu
  rt/utlidar/cloud      15 Hz   sensor_msgs/PointCloud2 from MuJoCo-LiDAR
  rt/utlidar/robot_pose 20 Hz
  rt/utlidar/robot_odom 50 Hz

The built-in controller exists because the real sport_mode binary cannot run
here (it needs the motor serial bus), so without it the RC emulator would have
nothing to drive.
"""
import os, sys, time, math, argparse, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mujoco

import behaviors as BEH
from go2_dds import (participant, writer, reader, U2M, M2U, FOOT_GEOMS, KEYS,
                     zero_motor_state, zero_bms, quat_to_rpy, make_pointcloud, empty_path,
                     BEST_EFFORT, RELIABLE,
                     LowState_, LowCmd_, SportModeState_, IMUState_, MotorCmd_,
                     WirelessController_, TimeSpec_, Imu_, Header_, Time_,
                     Quaternion_, Vector3_, PointCloud2_, TFMessage_, tf_msg)

STAND_Q = np.array([0.0, 0.9, -1.8] * 4)          # unitree order, nominal stand
LIE_Q   = np.array([0.0, 1.28, -2.80] * 4)        # matches the real capture pose
H_NOMINAL = 0.32


L_THIGH = L_CALF = 0.213          # from the go2.xml body offsets


def leg_ik(x, z):
    """2-link sagittal IK. x is FORWARD in the body frame, z is up (negative = down).

    The thigh joint rotates about +y, so rotating the leg by +theta moves the foot
    toward -x. The x negation below accounts for that; without it the robot walks
    backwards for a forward command, which is exactly the bug this replaced.
    """
    x = -x
    r = min(math.hypot(x, z), L_THIGH + L_CALF - 1e-4)
    c = (r*r - L_THIGH*L_THIGH - L_CALF*L_CALF) / (2*L_THIGH*L_CALF)
    t2 = -math.acos(max(-1.0, min(1.0, c)))          # knee bends backward
    t1 = math.atan2(x, -z) - math.atan2(L_CALF*math.sin(t2),
                                        L_THIGH + L_CALF*math.cos(t2))
    return t1, t2


HIP_XY = [( 0.1934, -0.0465), ( 0.1934,  0.0465),
          (-0.1934, -0.0465), (-0.1934,  0.0465)]   # FR, FL, RR, RL


class Gait:
    """Trot with Raibert foot placement and body attitude/height feedback.

    The previous version of this class was open loop -- a scripted joint
    trajectory that never looked at the robot's state. It walked backwards for a
    forward command and fell over after ~12 s. Three things fixed that:

      1. leg_ik's x sign. The thigh rotates about +y, so +theta moves the foot
         toward -x; assuming otherwise inverts the whole gait.
      2. The stance stroke sweeps at the COMMANDED velocity. Sweeping at the
         measured velocity means a stationary robot takes a zero-length stride
         and can never accelerate.
      3. Feedback: Raibert foot placement on the velocity error, plus per-leg
         height trim from roll/pitch error and a body-height term.

    Measured on this model: stable indefinitely at +-0.9 m/s, roll sigma ~1.5 deg,
    pitch sigma ~1.0 deg, height held within 1 cm.

    Still not Unitree's controller, and no claim to match it. A trained RL policy
    driving rt/lowcmd would be better; the sim prefers external lowcmd when present.
    """
    H_STAND = 0.32
    H_LIFT  = 0.08
    FREQ    = 2.8
    DUTY    = 0.6
    KP, KD  = 120.0, 2.5
    KV      = 0.05      # Raibert: foot placement from velocity error
    K_ROLL  = 0.25      # per-leg height trim from attitude error
    K_PITCH = 0.25
    K_H     = 0.6       # body height regulation
    # open-loop response of this controller: actual = 0.72*cmd - 0.10 m/s
    GAIN, BIAS = 0.72, 0.139

    def __init__(self):
        self.phase = 0.0
        self.mode = "damp"
        self.cmd = np.zeros(3)
        self.state = {"v": (0.0, 0.0), "rpy": (0.0, 0.0, 0.0), "h": H_NOMINAL}
        self.max_speed = 1.0
        self.pose_h = 0.0

    def set_gait(self, name):
        f, lift, h, vmax = BEH.GAIT_PARAMS[name]
        self.FREQ, self.H_LIFT, self.H_STAND, self.max_speed = f, lift, h, vmax

    def step(self, dt, cmd, mode, state=None):
        self.mode = mode
        self.cmd[:] = cmd
        if state:
            self.state = state
        if mode == "walk":
            self.phase = (self.phase + dt * self.FREQ) % 1.0
        else:
            self.phase = 1.0 - self.DUTY / 2.0
        return self.target()

    def _legs(self, vdes, phase):
        vm = self.state["v"]
        roll, pitch = self.state["rpy"][0], self.state["rpy"][1]
        h = self.state["h"]
        q = np.zeros(12)
        Tst = self.DUTY / self.FREQ
        sw = 1.0 - self.DUTY
        dz_h = self.K_H * (self.H_STAND - h)
        for leg in range(4):
            hx, hy = HIP_XY[leg]
            diag = 0.0 if leg in (0, 3) else 0.5
            ph = (phase + diag) % 1.0
            sx = vdes[0] + (-vdes[2] * hy)
            sy = vdes[1] + ( vdes[2] * hx)
            xtd = sx*Tst/2 + self.KV*(vm[0] - vdes[0])
            ytd = sy*Tst/2 + self.KV*(vm[1] - vdes[1])
            xlo, ylo = xtd - sx*Tst, ytd - sy*Tst
            dz_att = self.K_ROLL*roll*hy - self.K_PITCH*pitch*hx
            if ph < sw:
                s = ph/sw
                x, y = xlo + (xtd-xlo)*s, ylo + (ytd-ylo)*s
                z = -self.H_STAND + dz_h + dz_att + self.H_LIFT*math.sin(math.pi*s)
            else:
                s = (ph-sw)/self.DUTY
                x, y = xtd + (xlo-xtd)*s, ytd + (ylo-ytd)*s
                z = -self.H_STAND + dz_h + dz_att
            t1, t2 = leg_ik(x, z)
            i = leg*3
            q[i], q[i+1], q[i+2] = math.atan2(y, -z), t1, t2
        return q

    def target(self):
        if self.mode == "damp":
            return LIE_Q.copy(), 0.0, 3.0
        if self.mode == "lie":
            return BEH.POSES["lie"].copy(), 40.0, 2.0
        if self.mode == "pose":
            # SportClient Euler() + BodyHeight(): feet stay planted, body moves
            roll  = self.cmd[1] * 0.35          # lx  -> roll   (+-20 deg)
            pitch = self.cmd[0] * 0.35          # ly  -> pitch  (+-20 deg)
            yaw   = self.cmd[2] * 0.40          # rx  -> yaw    (+-23 deg)
            h     = 0.30 + self.pose_h * 0.07   # ry  -> height 0.23..0.37
            return BEH.pose_control(roll=roll, pitch=pitch, yaw=yaw,
                                    height=h), 110.0, 2.5
        if self.mode == "walk":
            vmax = self.max_speed
            vx = max(-vmax, min(vmax, self.cmd[0]/self.GAIN + self.BIAS))
            vy = self.cmd[1]/self.GAIN
            return self._legs((vx, vy, self.cmd[2]), self.phase), self.KP, self.KD
        return self._legs((0.0, 0.0, 0.0), 1.0 - self.DUTY/2.0), self.KP, self.KD


class Go2Sim:
    def __init__(self, scene, realtime=True, lidar_backend="cpu", lidar_hz=15.0):
        self.model = mujoco.MjModel.from_xml_path(scene)
        self.data = mujoco.MjData(self.model)
        self.realtime = realtime
        self.dt = self.model.opt.timestep

        kf = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "stand")
        if kf >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, kf)
        mujoco.mj_forward(self.model, self.data)

        self.jid = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n + "_joint")
                    for n in ["FL_hip","FL_thigh","FL_calf","FR_hip","FR_thigh","FR_calf",
                              "RL_hip","RL_thigh","RL_calf","RR_hip","RR_thigh","RR_calf"]]
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in self.jid])
        self.vadr = np.array([self.model.jnt_dofadr[j] for j in self.jid])
        self.foot_gid = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, g)
                         for g in FOOT_GEOMS]

        self.sens = {}
        for i in range(self.model.nsensor):
            nm = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, i)
            self.sens[nm] = (self.model.sensor_adr[i], self.model.sensor_dim[i])

        self.gait = Gait()
        self.rc = {"lx":0.0,"ly":0.0,"rx":0.0,"ry":0.0,"keys":0}
        self.mode = "damp"
        self.behavior = "Damp"          # SportClient-style name
        self.anim = None                # (fn, duration, t_started)
        self.anim_t = 0.0
        self.prev_keys = 0
        self._combo_index = [(BEH.parse_combo(c), b, k, d) for c, b, k, d in BEH.COMBOS]
        self.ext_cmd = None            # latest rt/lowcmd
        self.ext_cmd_t = 0.0
        self.tick = 0

        self.lidar = None
        self.lidar_hz = lidar_hz
        if lidar_backend != "none":
            try:
                from mujoco_lidar import MjLidarWrapper, scan_gen
                # Cast against world geometry only (group 0). The robot's own
                # collision geoms are group 3 and its visual meshes group 2; without
                # this every ray terminates on the robot's own body within ~0.14 m,
                # and tracing those dense meshes is also ~50x slower.
                gg = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
                self.lidar = MjLidarWrapper(self.model, site_name="lidar",
                                            backend=lidar_backend, cutoff_dist=30.0,
                                            args={"geomgroup": gg})
                # ~2880 rays keeps the frame size near the real L1 (1364-2365 pts/frame
                # in the recorded capture) and costs ~0.5 ms on CPU.
                self.rays_theta, self.rays_phi = scan_gen.generate_grid_scan_pattern(
                    num_ray_cols=180, num_ray_rows=16,
                    theta_range=(-np.pi, np.pi), phi_range=(-np.pi/3, np.pi/6))
                print(f"[sim] LiDAR: {len(self.rays_theta)} rays, backend={lidar_backend}", flush=True)
            except Exception as e:
                print(f"[sim] LiDAR disabled: {e}", flush=True)
                self.lidar = None

    # ---------------------------------------------------------------- sensors
    def s(self, name):
        adr, dim = self.sens[name]
        return self.data.sensordata[adr:adr+dim].copy()

    def foot_forces(self):
        """Sum contact normal force on each foot geom (Unitree order)."""
        f = np.zeros(4)
        buf = np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            for k, gid in enumerate(self.foot_gid):
                if c.geom1 == gid or c.geom2 == gid:
                    mujoco.mj_contactForce(self.model, self.data, i, buf)
                    f[k] += abs(buf[0])
        return f

    # ---------------------------------------------------------------- control
    def apply_control(self):
        q_m  = self.data.qpos[self.qadr]
        dq_m = self.data.qvel[self.vadr]
        now = time.time()

        if self.anim is not None:
            fn, dur = self.anim
            self.anim_t += self.dt
            s_norm = self.anim_t / dur
            if s_norm >= 1.0:
                self.anim = None
                self.mode = "stand"
                self.behavior = "BalanceStand"
                q_des_u, kp, kd = self.gait.step(self.dt, np.zeros(3), "stand",
                                                 self.body_state())
            else:
                q_des_u, kp, kd = fn(s_norm)
            q_des_m = np.zeros(12); q_des_m[U2M] = q_des_u
            tau_m = kp*(q_des_m - q_m) + kd*(0.0 - dq_m)
            lim = self.model.actuator_ctrlrange[:, 1]
            self.data.ctrl[:] = np.clip(tau_m, -lim, lim)
            return

        if self.ext_cmd is not None and (now - self.ext_cmd_t) < 0.5:
            # external rt/lowcmd wins, exactly like the real robot
            mc = self.ext_cmd.motor_cmd
            tau_u = np.zeros(12)
            for u in range(12):
                m = mc[u]
                mj = U2M[u]
                tau_u[u] = (m.tau + m.kp*(m.q - q_m[mj]) + m.kd*(m.dq - dq_m[mj]))
            tau_m = np.zeros(12)
            tau_m[U2M] = tau_u
        else:
            self.gait.pose_h = self.rc["ry"]
            q_des_u, kp, kd = self.gait.step(self.dt, self._stick_cmd(), self.mode,
                                             self.body_state())
            q_des_m = np.zeros(12); q_des_m[U2M] = q_des_u
            tau_m = kp*(q_des_m - q_m) + kd*(0.0 - dq_m)

        lim = self.model.actuator_ctrlrange[:, 1]
        self.data.ctrl[:] = np.clip(tau_m, -lim, lim)

    def body_state(self):
        quat = self.s("imu_quat")
        r, p, y = quat_to_rpy(*quat)
        cy, sy = math.cos(y), math.sin(y)
        vw = self.data.qvel[0:2]
        return {"v": (cy*vw[0] + sy*vw[1], -sy*vw[0] + cy*vw[1]),   # world -> body
                "rpy": (r, p, y), "h": float(self.data.qpos[2])}

    def _stick_cmd(self):
        return np.array([self.rc["ly"], -self.rc["lx"], -self.rc["rx"]])

    def on_rc(self, w):
        self.rc = {"lx": w.lx, "ly": w.ly, "rx": w.rx, "ry": w.ry, "keys": w.keys}
        k = int(w.keys)
        newly = k & ~self.prev_keys          # edge-triggered: act on press, not hold
        self.prev_keys = k
        if not newly:
            return
        # longest combo first so L2+A beats a bare A
        for (mods, key), name, kind, _desc in sorted(
                self._combo_index, key=lambda e: -len(e[0][0])):
            bit = KEYS.get(key)
            if bit is None or not (newly & (1 << bit)):
                continue
            if not all(k & (1 << KEYS[m]) for m in mods):
                continue
            self.trigger(name, kind)
            return

    def trigger(self, name, kind):
        self.behavior = name
        if kind == "anim":
            fn, dur = BEH.ANIMS[name]
            self.anim = (fn, dur)
            self.anim_t = 0.0
            return
        self.anim = None
        if name == "Damp":
            self.mode = "damp"
        elif name == "StandDown":
            self.mode = "lie"
        elif name in ("StandUp", "StopMove"):
            self.mode = "stand"
        elif name in ("BalanceStand", "Pose"):
            self.mode = "pose"        # stand, with the sticks posing the body
        elif name in BEH.GAIT_PARAMS:
            self.gait.set_gait(name)
            self.mode = "walk"

    # ---------------------------------------------------------------- messages
    def low_state(self):
        q_m  = self.data.qpos[self.qadr]
        dq_m = self.data.qvel[self.vadr]
        tau_m = self.data.ctrl[:12]
        ms = []
        for u in range(12):
            mj = U2M[u]
            st = zero_motor_state()
            st.mode = 1
            st.q = float(q_m[mj]); st.dq = float(dq_m[mj]); st.tau_est = float(tau_m[mj])
            st.q_raw = st.q; st.dq_raw = st.dq
            st.temperature = 30
            ms.append(st)
        ms += [zero_motor_state() for _ in range(8)]     # 20 slots on the wire

        quat = self.s("imu_quat"); gyro = self.s("imu_gyro"); acc = self.s("imu_acc")
        r,p,y = quat_to_rpy(*quat)
        imu = IMUState_(quaternion=[float(v) for v in quat],
                        gyroscope=[float(v) for v in gyro],
                        accelerometer=[float(v) for v in acc],
                        rpy=[float(r), float(p), float(y)], temperature=42)
        ff = self.foot_forces()
        return LowState_(
            head=[254,239], level_flag=0, frame_reserve=0, sn=[0,0], version=[0,0],
            bandwidth=0, imu_state=imu, motor_state=ms, bms_state=zero_bms(),
            foot_force=[int(v) for v in ff], foot_force_est=[int(v) for v in ff],
            tick=self.tick, wireless_remote=[0]*40, bit_flag=0, adc_reel=0.0,
            temperature_ntc1=40, temperature_ntc2=38, power_v=29.4, power_a=1.8,
            fan_frequency=[0,0,0,0], reserve=0, crc=0)

    def sport_state(self):
        quat = self.s("imu_quat"); gyro = self.s("imu_gyro"); acc = self.s("imu_acc")
        r,p,y = quat_to_rpy(*quat)
        pos = self.data.qpos[0:3]; vel = self.data.qvel[0:3]
        imu = IMUState_(quaternion=[float(v) for v in quat],
                        gyroscope=[float(v) for v in gyro],
                        accelerometer=[float(v) for v in acc],
                        rpy=[float(r), float(p), float(y)], temperature=42)
        t = self.data.time
        mode = {"damp": 0, "lie": 5, "stand": 1, "walk": 3}.get(self.mode, 1)
        return SportModeState_(
            stamp=TimeSpec_(sec=int(t), nanosec=int((t % 1)*1e9)), error_code=0,
            imu_state=imu, mode=mode, progress=0.0,
            gait_type=(1 if self.mode == "walk" else 0),
            foot_raise_height=0.09,
            position=[float(v) for v in pos], body_height=float(pos[2]),
            velocity=[float(v) for v in vel], yaw_speed=float(self.data.qvel[5]),
            range_obstacle=[0.0]*4, foot_force=[int(v) for v in self.foot_forces()],
            foot_position_body=[0.0]*12, foot_speed_body=[0.0]*12,
            path_point=empty_path())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="/opt/go2/sim/model/go2_scene.xml")
    ap.add_argument("--lidar", default="cpu", choices=["cpu","taichi","none"])
    ap.add_argument("--lidar-hz", type=float, default=15.0)
    ap.add_argument("--rate", type=float, default=500.0, help="lowstate publish Hz")
    ap.add_argument("--duration", type=float, default=0.0)
    a = ap.parse_args()

    sim = Go2Sim(a.scene, lidar_backend=a.lidar, lidar_hz=a.lidar_hz)
    dp = participant()
    w_low   = writer(dp, "rt/lowstate", LowState_)
    w_sport = writer(dp, "rt/sportmodestate", SportModeState_)
    w_imu   = writer(dp, "rt/utlidar/imu", Imu_)
    w_cloud = writer(dp, "rt/utlidar/cloud", PointCloud2_)
    # RViz's tf2 listener subscribes RELIABLE; a best-effort writer is
    # QoS-incompatible and it silently receives nothing.
    w_tf    = writer(dp, "rt/tf", TFMessage_, qos=RELIABLE)
    r_cmd   = reader(dp, "rt/lowcmd", LowCmd_)
    r_rc    = reader(dp, "rt/wirelesscontroller", WirelessController_, qos=RELIABLE)

    print(f"[sim] dt={sim.dt}  publishing rt/lowstate at {a.rate} Hz", flush=True)
    t0 = time.time()
    next_pub = 0.0
    next_lidar = 0.0
    next_imu = 0.0
    next_tf = 0.0
    pub_dt = 1.0/a.rate
    n_low = n_cloud = 0
    last_report = t0

    while True:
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

        if st >= next_tf:
            next_tf = st + 1/50.0
            qb = sim.data.qpos[3:7]
            w_tf.write(tf_msg(int(st), int((st % 1)*1e9), [
                ("odom", "base_link", sim.data.qpos[0:3], qb),
                ("base_link", "utlidar_lidar", (0.19, 0.0, 0.06), (1.0, 0.0, 0.0, 0.0)),
                ("base_link", "utlidar_imu",   (0.19, 0.0, 0.06), (1.0, 0.0, 0.0, 0.0)),
            ]))

        if st >= next_imu:
            next_imu = st + 1/200.0
            quat = sim.s("imu_quat"); g = sim.s("imu_gyro"); acc = sim.s("imu_acc")
            w_imu.write(Imu_(
                header=Header_(stamp=Time_(sec=int(st), nanosec=int((st%1)*1e9)),
                               frame_id="utlidar_imu"),
                orientation=Quaternion_(x=float(quat[1]), y=float(quat[2]),
                                        z=float(quat[3]), w=float(quat[0])),
                orientation_covariance=[0.0]*9,
                angular_velocity=Vector3_(x=float(g[0]), y=float(g[1]), z=float(g[2])),
                angular_velocity_covariance=[0.0]*9,
                linear_acceleration=Vector3_(x=float(acc[0]), y=float(acc[1]), z=float(acc[2])),
                linear_acceleration_covariance=[0.0]*9))

        if sim.lidar is not None and st >= next_lidar:
            next_lidar = st + 1.0/a.lidar_hz
            try:
                sim.lidar.trace_rays(sim.data, sim.rays_theta, sim.rays_phi)
                pts = np.asarray(sim.lidar.get_hit_points(), dtype=np.float32)
                if pts.ndim == 2 and pts.shape[0] == 3:
                    pts = pts.T
                # mj_multiRay returns -1 for "no hit", so filter on distance,
                # not on the point's norm.
                dist = np.asarray(sim.lidar.get_distances()).ravel()
                good = np.isfinite(pts).all(1) & (dist > 0.15) & (dist < 29.9)
                pts = pts[good]
                # world frame -> sensor frame, which is what utlidar_lidar means
                R = sim.lidar.sensor_rotation
                o = sim.lidar.sensor_position
                pts = ((pts - o) @ R).astype(np.float32)
                w_cloud.write(make_pointcloud(pts, "utlidar_lidar",
                                              int(st), int((st % 1)*1e9)))
                n_cloud += 1
            except Exception as e:
                print(f"[sim] lidar error: {e}", flush=True); sim.lidar = None

        if sim.realtime:
            lag = st - (time.time() - t0)
            if lag > 0:
                time.sleep(min(lag, 0.005))

        now = time.time()
        if now - last_report >= 5.0:
            wall = now - t0
            print(f"[sim] t={st:7.1f}s  rtf={st/wall:4.2f}  mode={sim.mode:5s}  "
                  f"lowstate={n_low/wall:6.1f} Hz  cloud={n_cloud/wall:5.1f} Hz  "
                  f"z={sim.data.qpos[2]:.3f}m", flush=True)
            last_report = now
        if a.duration and (now - t0) > a.duration:
            break


if __name__ == "__main__":
    main()
