#!/usr/bin/env python3
"""Go2 MuJoCo simulator with a Unitree DDS bridge.

Publishes the same topics the real robot does, so the Unitree userland, the
recorded-capture tooling and go2_ros2_sdk all see a plausible robot:

  rt/lowstate          500 Hz   motors, IMU, foot force, BMS
  rt/sportmodestate    500 Hz   pose, velocity, gait/mode
  rt/lowcmd            (in)     torque/PD commands -> applied to the model
  rt/wirelesscontroller(in)     RC sticks/buttons -> gait controller
  rt/api/sport/*       (rpc)    SportClient: Move, StandUp, Euler, ... (sport_api.py)
  rt/api/videohub/*    (rpc)    VideoClient.GetImageSample: front camera JPEG (video_api.py)
  rt/utlidar/imu       200 Hz   sensor_msgs/Imu
  rt/utlidar/cloud      15 Hz   sensor_msgs/PointCloud2 from MuJoCo-LiDAR
  rt/tf                 50 Hz   odom -> base_link -> utlidar_lidar

The built-in controller exists because the real sport_mode binary cannot run
here (it needs the motor serial bus), so without it the RC emulator would have
nothing to drive.
"""
import os, sys, time, math, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mujoco

import behaviors as BEH
from go2_dds import (U2M, FOOT_GEOMS, KEYS,
                     zero_motor_state, zero_bms, quat_to_rpy, empty_path,
                     LowState_, SportModeState_, IMUState_, TimeSpec_)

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

    Measured on this model: stable indefinitely at +-0.9 m/s commanded (~0.65 m/s
    actual -- the stride saturates at max_speed), roll sigma ~1.5 deg,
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
    # uncompensated, turning in place delivered ~47% of the commanded yaw rate
    # (0.4 / 0.8 / 1.5 rad/s -> 52 / 47 / 45 %); with this gain 88-91 %
    YAW_GAIN = 0.47

    def __init__(self):
        self.phase = 0.0
        self.mode = "damp"
        self.cmd = np.zeros(3)
        self.state = {"v": (0.0, 0.0), "rpy": (0.0, 0.0, 0.0), "h": H_NOMINAL}
        self.max_speed = 1.0
        self.pose_h = 0.0
        self.pose_rpy = None        # SportClient Euler(); overrides the sticks in pose mode

    def set_gait(self, name):
        f, lift, h, vmax = BEH.GAIT_PARAMS[name]
        self.FREQ, self.H_LIFT, self.H_STAND, self.max_speed = f, lift, h, vmax

    def stand_phase(self):
        """A gait phase with all four feet in stance.

        Stance is [sw, 1) for one diagonal pair and shifted by 0.5 for the other,
        so both are down only inside [sw, 0.5) -- this is its middle. The former
        1 - DUTY/2 (= 0.7) was mid-stance for one pair only and held the other
        mid-swing: every stand stood on three legs, FL 14 cm up, 14 deg roll.
        """
        sw = 1.0 - self.DUTY
        return sw + (0.5 - sw) / 2.0

    def step(self, dt, cmd, mode, state=None):
        self.mode = mode
        self.cmd[:] = cmd
        if state:
            self.state = state
        if mode == "walk":
            self.phase = (self.phase + dt * self.FREQ) % 1.0
        else:
            self.phase = self.stand_phase()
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
            if self.pose_rpy is not None:
                roll, pitch, yaw = self.pose_rpy
            else:
                roll  = self.cmd[1] * 0.35      # lx  -> roll   (+-20 deg)
                pitch = self.cmd[0] * 0.35      # ly  -> pitch  (+-20 deg)
                yaw   = self.cmd[2] * 0.40      # rx  -> yaw    (+-23 deg)
            h     = 0.30 + self.pose_h * 0.07   # ry  -> height 0.23..0.37
            return BEH.pose_control(roll=roll, pitch=pitch, yaw=yaw,
                                    height=h), 110.0, 2.5
        if self.mode == "walk":
            vmax = self.max_speed
            vx = max(-vmax, min(vmax, self.cmd[0]/self.GAIN + self.BIAS))
            vy = self.cmd[1]/self.GAIN
            wz = self.cmd[2]/self.YAW_GAIN
            return self._legs((vx, vy, wz), self.phase), self.KP, self.KD
        return self._legs((0.0, 0.0, 0.0), self.stand_phase()), self.KP, self.KD


class Go2Sim:
    RC_DEADBAND = 0.05      # a stick past this takes control back from the API

    def __init__(self, scene, realtime=True, lidar_backend="cpu", lidar_hz=15.0,
                 move_timeout=1.0):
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

        # SportClient.Move: body velocity in m/s and rad/s, held for
        # move_timeout seconds of sim time after the last call. How long the
        # real Go2 keeps going without a fresh Move is not documented -- measure
        # it on the robot and set this to match.
        self.move_timeout = move_timeout
        self.api_vel = None            # np.array([vx, vy, vyaw]) or None
        self.api_vel_until = 0.0
        # Standing up here is a PD snap that reaches height in ~0.1 s, not the
        # real robot's ~1.5 s routine. Walking off before the body settles
        # flips the robot (measured: Move at 0.1 s rolls it 175 deg, at 0.5 s
        # it is fine), so Move is ignored until then.
        self.settle_until = 0.0
        self.joystick = True           # SportClient.SwitchJoystick
        self.speed_level = 0           # SportClient.SpeedLevel: -1 slow, 0 normal, 1 fast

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
            q_des_u, kp, kd = self.gait.step(self.dt, self._vel_cmd(), self.mode,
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

    def _vel_cmd(self):
        """Body velocity command: the API's Move while it is live, else the sticks.

        Gait treats cmd as the desired velocity in m/s (rad/s for yaw), so a full
        stick is 1 m/s and Move's units pass straight through.
        """
        if self.api_vel is not None:
            if self.data.time <= self.api_vel_until:
                return self.api_vel
            # Move went quiet: stop walking and hold a balanced stand
            self.api_vel = None
            if self.mode == "walk":
                self.mode = "stand"
                self.behavior = "BalanceStand"
        return np.array([self.rc["ly"], -self.rc["lx"], -self.rc["rx"]])

    def api_move(self, vx, vy, vyaw):
        """SportClient.Move. Ignored unless the robot is up -- it cannot walk
        out of damp or a lie-down, and starting to would be a surprise."""
        if self.anim is not None or self.mode not in ("stand", "pose", "walk"):
            return False
        if self.data.time < self.settle_until:
            return False
        self.api_vel = np.array([vx, vy, vyaw], dtype=float)
        self.api_vel_until = self.data.time + self.move_timeout
        self.gait.pose_rpy = None
        if self.mode != "walk":
            self.mode = "walk"
            self.behavior = "Move"
        return True

    def api_stop(self):
        self.api_vel = None
        self.trigger("StopMove", "mode")

    def on_lowcmd(self, s):
        self.ext_cmd = s
        self.ext_cmd_t = time.time()

    def on_rc(self, w):
        if not self.joystick:
            return
        self.rc = {"lx": w.lx, "ly": w.ly, "rx": w.rx, "ry": w.ry, "keys": w.keys}
        # The remote publishes at 50 Hz even when idle, so only a stick actually
        # being pushed takes control back from the API.
        if max(abs(w.lx), abs(w.ly), abs(w.rx), abs(w.ry)) > self.RC_DEADBAND:
            self.api_vel = None
            self.gait.pose_rpy = None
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
        self.api_vel = None
        self.gait.pose_rpy = None
        if kind == "anim":
            fn, dur = BEH.ANIMS[name]
            self.anim = (fn, dur)
            self.anim_t = 0.0
            return
        self.anim = None
        if self.mode in ("damp", "lie") and name in ("StandUp", "StopMove", "BalanceStand", "Pose"):
            self.settle_until = self.data.time + 1.0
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
    # SportModeState.mode codes from Unitree's sport-service documentation:
    # 0 idle, 1 balanceStand, 2 pose, 3 locomotion, 5 lieDown, 6 jointLock,
    # 7 damping, 8 recoveryStand, 10 sit, 11 frontFlip, 12 frontJump,
    # 13 frontPounce. Not yet checked against a real capture -- run
    # tools/analyze_full.py on one and compare before trusting the exact values.
    MODE_CODES = {"damp": 7, "lie": 5, "stand": 1, "pose": 1, "walk": 3}
    ANIM_CODES = {"RecoveryStand": 8, "Sit": 10, "FrontJump": 12, "FrontPounce": 13}

    def sport_mode(self):
        """(SportModeState.mode, progress). progress is the running animation's
        fraction done, which is what lets a client wait for one to finish."""
        if self.anim is not None:
            fn, dur = self.anim
            return self.ANIM_CODES.get(self.behavior, 1), float(min(1.0, self.anim_t/dur))
        if self.mode == "pose" and self.behavior == "Pose":
            return 2, 0.0
        return self.MODE_CODES.get(self.mode, 0), 0.0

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
        mode, progress = self.sport_mode()
        return SportModeState_(
            stamp=TimeSpec_(sec=int(t), nanosec=int((t % 1)*1e9)), error_code=0,
            imu_state=imu, mode=mode, progress=progress,
            gait_type=(1 if self.mode == "walk" else 0),
            foot_raise_height=0.09,
            position=[float(v) for v in pos], body_height=float(pos[2]),
            velocity=[float(v) for v in vel], yaw_speed=float(self.data.qvel[5]),
            range_obstacle=[0.0]*4, foot_force=[int(v) for v in self.foot_forces()],
            foot_position_body=[0.0]*12, foot_speed_body=[0.0]*12,
            path_point=empty_path())


def add_sim_args(ap):
    ap.add_argument("--lidar-hz", type=float, default=15.0)
    ap.add_argument("--rate", type=float, default=500.0, help="lowstate publish Hz")
    ap.add_argument("--move-timeout", type=float, default=1.0,
                    help="seconds a SportClient.Move keeps the robot walking")
    ap.add_argument("--camera-size", default="1280x720",
                    help="front camera frame, WxH (VideoClient.GetImageSample)")


def camera_size(a):
    w, h = a.camera_size.lower().split("x")
    return int(w), int(h)


def main():
    from bridge import SimBridge
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="/opt/go2/sim/model/go2_scene.xml")
    ap.add_argument("--lidar", default="cpu", choices=["cpu","taichi","none"])
    ap.add_argument("--duration", type=float, default=0.0)
    add_sim_args(ap)
    a = ap.parse_args()

    sim = Go2Sim(a.scene, lidar_backend=a.lidar, lidar_hz=a.lidar_hz,
                 move_timeout=a.move_timeout)
    bridge = SimBridge(sim, rate=a.rate, lidar_hz=a.lidar_hz, camera_size=camera_size(a))

    print(f"[sim] dt={sim.dt}  publishing rt/lowstate at {a.rate} Hz", flush=True)
    t0 = time.time()
    last_report = t0
    while True:
        bridge.step()
        st = sim.data.time

        if sim.realtime:
            lag = st - (time.time() - t0)
            if lag > 0:
                time.sleep(min(lag, 0.005))

        now = time.time()
        if now - last_report >= 5.0:
            print(bridge.status(now - t0), flush=True)
            last_report = now
        if a.duration and (now - t0) > a.duration:
            break


if __name__ == "__main__":
    main()
