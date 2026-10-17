#!/usr/bin/env python3
"""Live rate/value monitor for the simulated Go2 bus."""
import os, sys, time, math
sys.path.insert(0, "/opt/go2/sim")
import numpy as np
from go2_dds import (participant, reader, LowState_, SportModeState_,
                     WirelessController_, Imu_, RELIABLE)
from go2_dds import PointCloud2_

dp = participant()
rs = {"rt/lowstate": reader(dp, "rt/lowstate", LowState_),
      "rt/sportmodestate": reader(dp, "rt/sportmodestate", SportModeState_),
      "rt/utlidar/imu": reader(dp, "rt/utlidar/imu", Imu_),
      "rt/utlidar/cloud": reader(dp, "rt/utlidar/cloud", PointCloud2_),
      "rt/wirelesscontroller": reader(dp, "rt/wirelesscontroller", WirelessController_, qos=RELIABLE)}
n = {k: 0 for k in rs}; last = {k: None for k in rs}
t0 = time.time(); tick = t0
print("monitoring simulated bus ... (ctrl-C to stop)", flush=True)
while True:
    for k, r in rs.items():
        for s in r.take(N=200):
            n[k] += 1; last[k] = s
    time.sleep(0.002)
    if time.time() - tick >= 2.0:
        el = time.time() - t0; tick = time.time()
        parts = [f"{k.split('/')[-1]}={n[k]/el:6.1f}Hz" for k in rs]
        print("  " + "  ".join(parts), flush=True)
        ls = last["rt/lowstate"]; sm = last["rt/sportmodestate"]
        pc = last["rt/utlidar/cloud"]; rc = last["rt/wirelesscontroller"]
        if ls:
            q = ls.imu_state.quaternion
            print(f"    imu |q|={math.sqrt(sum(x*x for x in q)):.4f} "
                  f"rpy=({math.degrees(ls.imu_state.rpy[0]):+.1f},"
                  f"{math.degrees(ls.imu_state.rpy[1]):+.1f},"
                  f"{math.degrees(ls.imu_state.rpy[2]):+.1f})deg  "
                  f"FR_thigh q={ls.motor_state[1].q:+.3f} tau={ls.motor_state[1].tau_est:+.2f}  "
                  f"feet={list(ls.foot_force)}", flush=True)
        if sm:
            print(f"    mode={sm.mode} gait={sm.gait_type} h={sm.body_height:.3f}m "
                  f"pos=({sm.position[0]:+.2f},{sm.position[1]:+.2f}) "
                  f"v=({sm.velocity[0]:+.2f},{sm.velocity[1]:+.2f})", flush=True)
        if pc:
            print(f"    cloud {pc.width} pts frame={pc.header.frame_id!r}", flush=True)
        if rc:
            print(f"    rc lx={rc.lx:+.2f} ly={rc.ly:+.2f} rx={rc.rx:+.2f} keys=0x{rc.keys:04x}", flush=True)
