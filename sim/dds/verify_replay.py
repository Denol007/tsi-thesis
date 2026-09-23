#!/usr/bin/env python3
"""Subscribe to the replayed bus and confirm the data is real and correctly typed."""
import sys, os, time, math, importlib, pkgutil
sys.path.insert(0, os.environ.get("GO2_IDL", "/opt/go2/pkg"))
import numpy as np
import cyclonedds.idl as _cidl
from cyclonedds.domain import DomainParticipant
from cyclonedds.topic import Topic
from cyclonedds.sub import DataReader
from cyclonedds.core import Qos, Policy
import unitree_sdk2py.idl as idlroot
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_, SportModeState_
from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_, Imu_

SECS = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0
dp = DomainParticipant()
qos = Qos(Policy.Reliability.BestEffort, Policy.History.KeepLast(10))

subs = {
    "rt/lowstate": (LowState_, DataReader(dp, Topic(dp, "rt/lowstate", LowState_), qos=qos)),
    "rt/sportmodestate": (SportModeState_, DataReader(dp, Topic(dp, "rt/sportmodestate", SportModeState_), qos=qos)),
    "rt/utlidar/imu": (Imu_, DataReader(dp, Topic(dp, "rt/utlidar/imu", Imu_), qos=qos)),
    "rt/utlidar/cloud": (PointCloud2_, DataReader(dp, Topic(dp, "rt/utlidar/cloud", PointCloud2_), qos=qos)),
}
counts = {k: 0 for k in subs}
last = {k: None for k in subs}

print(f"listening {SECS}s on the replayed bus ...", flush=True)
t0 = time.time()
while time.time() - t0 < SECS:
    for k, (cls, rd) in subs.items():
        for s in rd.take(N=100):
            counts[k] += 1
            last[k] = s
    time.sleep(0.002)
dur = time.time() - t0

print(f"\n=== received over {dur:.1f}s ===")
for k in subs:
    print(f"  {k:26s} {counts[k]:7d} msgs  {counts[k]/dur:8.1f} Hz")

ok = True
s = last["rt/lowstate"]
if s:
    qn = math.sqrt(sum(x*x for x in s.imu_state.quaternion))
    an = math.sqrt(sum(x*x for x in s.imu_state.accelerometer))
    print(f"\n  lowstate  |quat|={qn:.6f}  |accel|={an:.3f} m/s2  "
          f"pitch={math.degrees(s.imu_state.rpy[1]):+.2f}deg  soc={s.bms_state.soc}%")
    print(f"            FR_thigh q={s.motor_state[1].q:+.4f} rad  T={s.motor_state[1].temperature}C")
    ok &= abs(qn - 1.0) < 1e-3
c = last["rt/utlidar/cloud"]
if c:
    pts = c.width * c.height
    raw = np.frombuffer(bytes(c.data), dtype=np.uint8)
    xyz = raw.reshape(-1, c.point_step)[:, :12].copy().view(np.float32).reshape(-1, 3)
    r = np.linalg.norm(xyz[np.isfinite(xyz).all(1)], axis=1)
    print(f"  cloud     {pts} pts  frame={c.header.frame_id!r}  range {r.min():.2f}-{r.max():.2f} m")
print(f"\nRESULT: {'PASS - replayed bus carries valid, correctly typed sensor data' if ok and all(counts.values()) else 'FAIL'}")
