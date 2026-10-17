#!/usr/bin/env python3
"""Go2 telemetry window — everything the robot publishes, live.

A third native window alongside the MuJoCo viewer and the RC remote. It is a
pure DDS subscriber: it holds no reference to the simulator, so it shows exactly
what a real Go2 would put on the bus and works just as well pointed at hardware.

  python telemetry_tk.py
"""
import os, sys, time, math, threading
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import tkinter as tk

from go2_dds import (participant, reader, RELIABLE,
                     LowState_, SportModeState_, WirelessController_,
                     Imu_, PointCloud2_)

BG, PANEL, TXT, ACC, DIM = "#14161a", "#1b1e23", "#d8dce2", "#5bc0f8", "#6b7480"
OK, WARN, BAD = "#8fe3a0", "#e8c46a", "#e8776a"
JOINTS = ["FR_hip", "FR_thigh", "FR_calf", "FL_hip", "FL_thigh", "FL_calf",
          "RR_hip", "RR_thigh", "RR_calf", "RL_hip", "RL_thigh", "RL_calf"]
MODES = {0: "idle", 1: "stand", 2: "pose", 3: "walk", 5: "prone", 6: "locked",
         7: "damp", 8: "recovery", 10: "sit", 12: "jump", 13: "pounce"}


class Bus:
    """Subscribes and keeps the latest sample + a rolling rate for each topic."""
    TOPICS = [("rt/lowstate", LowState_, None),
              ("rt/sportmodestate", SportModeState_, None),
              ("rt/utlidar/imu", Imu_, None),
              ("rt/utlidar/cloud", PointCloud2_, None),
              ("rt/wirelesscontroller", WirelessController_, RELIABLE)]

    def __init__(self):
        self.dp = participant()
        self.r = {}
        self.last = {}
        self.n = {}
        self.t0 = {}
        self.hz = {}
        for name, typ, qos in self.TOPICS:
            self.r[name] = reader(self.dp, name, typ, qos=qos) if qos else reader(self.dp, name, typ)
            self.last[name] = None
            self.n[name] = 0
            self.t0[name] = time.time()
            self.hz[name] = 0.0
        threading.Thread(target=self._spin, daemon=True).start()

    def _spin(self):
        while True:
            now = time.time()
            for name, rd in self.r.items():
                for s in rd.take(N=200):
                    self.last[name] = s
                    self.n[name] += 1
                dt = now - self.t0[name]
                if dt >= 1.0:
                    self.hz[name] = self.n[name] / dt
                    self.n[name] = 0
                    self.t0[name] = now
            time.sleep(0.002)


class App:
    def __init__(self, root, bus):
        self.bus = bus
        root.title("Unitree Go2 — Telemetry")
        root.configure(bg=BG)
        root.resizable(False, False)

        head = tk.Frame(root, bg=BG); head.pack(fill="x", padx=12, pady=(10, 2))
        self.hdr = tk.Label(head, bg=BG, fg=ACC, font=("Menlo", 13, "bold"),
                            anchor="w", text="waiting for rt/lowstate …")
        self.hdr.pack(fill="x")
        self.rates = tk.Label(head, bg=BG, fg=DIM, font=("Menlo", 10), anchor="w", justify="left")
        self.rates.pack(fill="x", pady=(2, 0))

        body = tk.Frame(root, bg=BG); body.pack(padx=12, pady=8)
        self.motors = self._panel(body, "MOTORS  (q rad · dq rad/s · tau N·m · T °C)", 0, 0, 62, 15)
        right = tk.Frame(body, bg=BG); right.grid(row=0, column=1, sticky="n", padx=(10, 0))
        self.imu   = self._panel(right, "IMU", 0, 0, 44, 7, pack=True)
        self.feet  = self._panel(right, "FEET / CONTACT", 1, 0, 44, 4, pack=True)
        self.power = self._panel(right, "POWER / BMS", 2, 0, 44, 4, pack=True)
        self.lidar = self._panel(right, "LIDAR", 3, 0, 44, 4, pack=True)
        self.state = self._panel(right, "BODY / RC", 4, 0, 44, 6, pack=True)
        self.tick()

    def _panel(self, parent, title, r, c, w, h, pack=False):
        f = tk.Frame(parent, bg=PANEL, highlightbackground="#2b2f36", highlightthickness=1)
        if pack: f.pack(fill="x", pady=(0, 8))
        else:    f.grid(row=r, column=c, sticky="n")
        tk.Label(f, text=title, bg=PANEL, fg=ACC, font=("Menlo", 10, "bold"),
                 anchor="w").pack(fill="x", padx=8, pady=(5, 0))
        t = tk.Text(f, width=w, height=h, bg=PANEL, fg=TXT, relief="flat",
                    font=("Menlo", 10), padx=8, pady=4, wrap="none",
                    highlightthickness=0, insertbackground=PANEL)
        t.pack()
        t.configure(state="disabled")
        for tag, col in (("ok", OK), ("warn", WARN), ("bad", BAD), ("dim", DIM)):
            t.tag_configure(tag, foreground=col)
        return t

    @staticmethod
    def _set(widget, lines):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        for text, tag in lines:
            widget.insert("end", text + "\n", tag or ())
        widget.configure(state="disabled")

    def tick(self):
        b = self.bus
        ls = b.last["rt/lowstate"]; sm = b.last["rt/sportmodestate"]
        im = b.last["rt/utlidar/imu"]; pc = b.last["rt/utlidar/cloud"]
        rc = b.last["rt/wirelesscontroller"]

        mode = MODES.get(sm.mode, f"?{sm.mode}") if sm else "—"
        self.hdr.configure(text=f"mode {mode}    "
                                f"gait {sm.gait_type if sm else '—'}    "
                                f"height {sm.body_height:.3f} m" if sm else "no data")
        self.rates.configure(text="   ".join(
            f"{n.split('/')[-1]} {b.hz[n]:6.1f} Hz" for n in b.hz))

        if ls:
            rows = []
            for i, nm in enumerate(JOINTS):
                m = ls.motor_state[i]
                tag = "bad" if m.temperature > 80 else ("warn" if m.temperature > 60 else None)
                rows.append((f"{nm:9s} {m.q:+7.3f} {m.dq:+8.3f} {m.tau_est:+8.2f}  "
                             f"{m.temperature:3d}  lost {m.lost}", tag))
            self._set(self.motors, rows)

            q = ls.imu_state.quaternion; g = ls.imu_state.gyroscope; a = ls.imu_state.accelerometer
            r, p, y = ls.imu_state.rpy
            qn = math.sqrt(sum(v*v for v in q)); an = math.sqrt(sum(v*v for v in a))
            self._set(self.imu, [
                (f"quat  w{q[0]:+.4f} x{q[1]:+.4f} y{q[2]:+.4f} z{q[3]:+.4f}", None),
                (f"|q|   {qn:.6f}", "ok" if abs(qn-1) < 1e-3 else "bad"),
                (f"rpy   {math.degrees(r):+7.2f}  {math.degrees(p):+7.2f}  {math.degrees(y):+7.2f}  deg", None),
                (f"gyro  {g[0]:+7.3f}  {g[1]:+7.3f}  {g[2]:+7.3f}  rad/s", None),
                (f"accel {a[0]:+7.3f}  {a[1]:+7.3f}  {a[2]:+7.3f}  m/s²", None),
                (f"|a|   {an:6.3f}  ({'≈1g' if abs(an-9.81) < 0.6 else 'moving'})", "dim"),
                (f"temp  {ls.imu_state.temperature} °C", None)])

            ff = list(ls.foot_force)
            self._set(self.feet, [
                ("        FR      FL      RR      RL", "dim"),
                ("force " + "".join(f"{v:8d}" for v in ff), None),
                ("down  " + "".join(f"{'  yes ' if v > 5 else '   -  '}" for v in ff),
                 "ok" if sum(1 for v in ff if v > 5) >= 2 else "warn"),
                (f"stance {sum(1 for v in ff if v > 5)}/4", "dim")])

            bms = ls.bms_state
            cells = [c for c in bms.cell_vol if c]
            soc_tag = "bad" if bms.soc < 20 else ("warn" if bms.soc < 40 else "ok")
            self._set(self.power, [
                (f"SOC   {bms.soc:3d} %     cycles {bms.cycle}", soc_tag),
                (f"pack  {ls.power_v:6.2f} V   {ls.power_a:+6.2f} A", None),
                (f"cells n={len(cells)}  {min(cells) if cells else 0}–{max(cells) if cells else 0} mV"
                 f"  Δ{(max(cells)-min(cells)) if cells else 0}", None),
                (f"board {ls.temperature_ntc1} / {ls.temperature_ntc2} °C   "
                 f"bms {list(bms.bq_ntc)}", "dim")])

        if pc:
            raw = np.frombuffer(bytes(pc.data), dtype=np.uint8)
            n = pc.width * pc.height
            rng = "—"
            if n and pc.point_step >= 12:
                xyz = raw.reshape(-1, pc.point_step)[:, :12].copy().view(np.float32).reshape(-1, 3)
                d = np.linalg.norm(xyz[np.isfinite(xyz).all(1)], axis=1)
                if len(d):
                    rng = f"{d.min():.2f} – {d.max():.2f} m   mean {d.mean():.2f}"
            self._set(self.lidar, [
                (f"frame  {pc.header.frame_id}", None),
                (f"points {n}   step {pc.point_step} B", None),
                (f"range  {rng}", None),
                (f"fields {', '.join(f.name for f in pc.fields)}", "dim")])

        lines = []
        if sm:
            lines += [(f"pos    {sm.position[0]:+7.3f} {sm.position[1]:+7.3f} {sm.position[2]:+7.3f} m", None),
                      (f"vel    {sm.velocity[0]:+7.3f} {sm.velocity[1]:+7.3f} {sm.velocity[2]:+7.3f} m/s", None),
                      (f"yawrate {sm.yaw_speed:+6.3f} rad/s   err {sm.error_code}",
                       "warn" if sm.error_code else None)]
        if im:
            lines.append((f"lidar-imu |q| {math.sqrt(im.orientation.w**2+im.orientation.x**2+im.orientation.y**2+im.orientation.z**2):.4f}", "dim"))
        if rc:
            lines += [(f"rc     lx{rc.lx:+.2f} ly{rc.ly:+.2f} rx{rc.rx:+.2f} ry{rc.ry:+.2f}", None),
                      (f"keys   0x{rc.keys:04x}", None)]
        self._set(self.state, lines or [("no data", "dim")])

        self.hdr.after(100, self.tick)


if __name__ == "__main__":
    root = tk.Tk()
    App(root, Bus())
    root.lift(); root.attributes("-topmost", True)
    root.after(600, lambda: root.attributes("-topmost", False))
    print("[telemetry] subscribed to rt/lowstate, sportmodestate, utlidar/*, wirelesscontroller", flush=True)
    root.mainloop()
