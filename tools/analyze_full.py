#!/usr/bin/env python3
"""Per-signal analysis of the Go2 DDS capture: motors, IMU, LiDAR, odometry."""
import sys, os, json, struct, math, importlib, pkgutil
sys.path.insert(0, os.environ.get("GO2_IDL", "/opt/go2/pkg"))
import numpy as np
import cyclonedds.idl as _cidl
import unitree_sdk2py.idl as idlroot

D = os.environ.get("CAP", "/opt/go2/capture")

def registry():
    reg, prefix = {}, "unitree_sdk2py.idl."
    for mi in pkgutil.walk_packages(idlroot.__path__, prefix):
        try: mod = importlib.import_module(mi.name)
        except Exception: continue
        pp = mi.name[len(prefix):]
        if "." not in pp: continue
        im = pp.rsplit(".",1)[0]
        for nm in dir(mod):
            o = getattr(mod, nm)
            if (isinstance(o,type) and issubclass(o,_cidl.IdlStruct)
                    and o is not _cidl.IdlStruct and o.__module__==mi.name):
                reg[f"{im.replace('.','::')}::{nm}"] = o
    return reg

S = json.load(open(os.path.join(D,"summary.json")))
REG = registry()

def read(topic, limit=None):
    m = S["topics"][topic]
    cls = REG[m["type"]]
    out=[]
    with open(os.path.join(D, m["slug"]+".cdr"),"rb") as f:
        while True:
            h=f.read(12)
            if len(h)<12: break
            t,n = struct.unpack("<dI",h)
            b=f.read(n)
            if len(b)<n: break
            try: out.append((t, cls.deserialize(b)))
            except Exception: pass
            if limit and len(out)>=limit: break
    return out

def col(a):
    a=np.asarray(a,dtype=float)
    return f"min={a.min():+9.4f} max={a.max():+9.4f} mean={a.mean():+9.4f} std={a.std():7.4f}"

print("="*100)
print("GO2 SENSOR / ACTUATOR ANALYSIS")
print("="*100)

# ---------------------------------------------------------------- LowState
ls = read("rt/lowstate")
print(f"\n## rt/lowstate  — {len(ls)} samples @ {S['topics']['rt/lowstate']['hz']:.1f} Hz\n")
q  = np.array([[m.q   for m in s.motor_state[:12]] for _,s in ls])
dq = np.array([[m.dq  for m in s.motor_state[:12]] for _,s in ls])
tau= np.array([[m.tau_est for m in s.motor_state[:12]] for _,s in ls])
tmp= np.array([[m.temperature for m in s.motor_state[:12]] for _,s in ls])
lost=np.array([[m.lost for m in s.motor_state[:12]] for _,s in ls])
JN=["FR_hip","FR_thigh","FR_calf","FL_hip","FL_thigh","FL_calf",
    "RR_hip","RR_thigh","RR_calf","RL_hip","RL_thigh","RL_calf"]
print("### Motors (12 leg joints)")
print(f"{'joint':10s} {'q min':>8s} {'q max':>8s} {'q mean':>8s} | {'dq max':>7s} | {'tau min':>8s} {'tau max':>8s} | {'T':>4s} | lost")
print("-"*96)
for i,n in enumerate(JN):
    print(f"{n:10s} {q[:,i].min():+8.4f} {q[:,i].max():+8.4f} {q[:,i].mean():+8.4f} | "
          f"{np.abs(dq[:,i]).max():7.3f} | {tau[:,i].min():+8.3f} {tau[:,i].max():+8.3f} | "
          f"{int(tmp[:,i].max()):4d} | {int(lost[:,i].max())}")
print(f"\nmotor range of motion this capture: max |q| excursion = {np.abs(q.max(0)-q.min(0)).max():.4f} rad "
      f"-> robot was {'MOVING' if np.abs(q.max(0)-q.min(0)).max()>0.05 else 'essentially STATIONARY'}")

imu_q = np.array([s.imu_state.quaternion for _,s in ls])
imu_g = np.array([s.imu_state.gyroscope for _,s in ls])
imu_a = np.array([s.imu_state.accelerometer for _,s in ls])
imu_r = np.array([s.imu_state.rpy for _,s in ls])
print("\n### Body IMU (in LowState)")
print(f"  |quat|        {col(np.linalg.norm(imu_q,axis=1))}   <- unit-norm check")
print(f"  roll  (deg)   {col(np.degrees(imu_r[:,0]))}")
print(f"  pitch (deg)   {col(np.degrees(imu_r[:,1]))}")
print(f"  yaw   (deg)   {col(np.degrees(imu_r[:,2]))}")
print(f"  gyro  (rad/s) {col(np.linalg.norm(imu_g,axis=1))}  (magnitude)")
print(f"  accel (m/s2)  {col(np.linalg.norm(imu_a,axis=1))}  (magnitude; 9.81 = at rest)")
print(f"  imu temp      {ls[-1][1].imu_state.temperature} C")

ff = np.array([s.foot_force for _,s in ls])
print("\n### Foot force sensors (FR FL RR RL)")
for i,n in enumerate(["FR","FL","RR","RL"]):
    print(f"  {n}  {col(ff[:,i])}")

bms=[s.bms_state for _,s in ls]
pv=np.array([s.power_v for _,s in ls]); pa=np.array([s.power_a for _,s in ls])
cv=np.array(bms[-1].cell_vol)
print("\n### Power / BMS")
print(f"  SOC {bms[0].soc}% -> {bms[-1].soc}%   cycles={bms[-1].cycle}")
print(f"  pack V  {col(pv)}")
print(f"  pack A  {col(pa)}")
print(f"  cells(mV) n={len(cv)} min={cv.min()} max={cv.max()} spread={cv.max()-cv.min()} mV")
print(f"  NTC  bq={list(bms[-1].bq_ntc)}  mcu={list(bms[-1].mcu_ntc)}  board={ls[-1][1].temperature_ntc1},{ls[-1][1].temperature_ntc2} C")

# ---------------------------------------------------------------- LowCmd
lc = read("rt/lowcmd")
print(f"\n## rt/lowcmd — {len(lc)} samples (commands TO the motors)\n")
cq  = np.array([[m.q   for m in s.motor_cmd[:12]] for _,s in lc])
ckp = np.array([[m.kp  for m in s.motor_cmd[:12]] for _,s in lc])
ckd = np.array([[m.kd  for m in s.motor_cmd[:12]] for _,s in lc])
ctau= np.array([[m.tau for m in s.motor_cmd[:12]] for _,s in lc])
print(f"  cmd q      {col(cq)}")
print(f"  cmd kp     {col(ckp)}   <- 0 = torque/damping mode, >0 = position hold")
print(f"  cmd kd     {col(ckd)}")
print(f"  cmd tau    {col(ctau)}")
n = min(len(ls), len(lc))
print(f"  tracking error |q_cmd - q_meas| mean = {np.abs(cq[:n]-q[:n]).mean():.5f} rad")

# ---------------------------------------------------------------- IMU topic
im = read("rt/utlidar/imu")
print(f"\n## rt/utlidar/imu — {len(im)} samples @ {S['topics']['rt/utlidar/imu']['hz']:.1f} Hz\n")
ga=np.array([[s.angular_velocity.x,s.angular_velocity.y,s.angular_velocity.z] for _,s in im])
la=np.array([[s.linear_acceleration.x,s.linear_acceleration.y,s.linear_acceleration.z] for _,s in im])
oq=np.array([[s.orientation.w,s.orientation.x,s.orientation.y,s.orientation.z] for _,s in im])
print(f"  |quat|        {col(np.linalg.norm(oq,axis=1))}")
print(f"  gyro  (rad/s) {col(np.linalg.norm(ga,axis=1))}")
print(f"  accel (m/s2)  {col(np.linalg.norm(la,axis=1))}")
print(f"  frame_id      {im[-1][1].header.frame_id!r}")

# ---------------------------------------------------------------- LiDAR
for tn in ["rt/utlidar/cloud","rt/utlidar/cloud_deskewed","rt/utlidar/cloud_base"]:
    pc = read(tn, limit=40)
    if not pc: continue
    s0 = pc[0][1]
    npts = np.array([p.width*p.height for _,p in pc])
    print(f"\n## {tn} — {S['topics'][tn]['count']} frames @ {S['topics'][tn]['hz']:.1f} Hz")
    print(f"  frame_id={s0.header.frame_id!r}  point_step={s0.point_step}B  is_dense={s0.is_dense}")
    print(f"  fields: {', '.join(f'{f.name}(off{f.offset},dt{f.datatype})' for f in s0.fields)}")
    print(f"  points/frame: min={npts.min()} max={npts.max()} mean={npts.mean():.0f}")
    raw=np.frombuffer(bytes(s0.data),dtype=np.uint8)
    if s0.point_step>=12 and len(raw)>=s0.point_step*10:
        arr=raw.reshape(-1,s0.point_step)[:, :12].copy()
        xyz=arr.view(np.float32).reshape(-1,3)
        good=np.isfinite(xyz).all(1)
        xyz=xyz[good]
        if len(xyz):
            r=np.linalg.norm(xyz,axis=1)
            print(f"  XYZ extent  x[{xyz[:,0].min():+.2f},{xyz[:,0].max():+.2f}] "
                  f"y[{xyz[:,1].min():+.2f},{xyz[:,1].max():+.2f}] "
                  f"z[{xyz[:,2].min():+.2f},{xyz[:,2].max():+.2f}] m")
            print(f"  range       min={r.min():.3f} max={r.max():.3f} mean={r.mean():.3f} m")

# ---------------------------------------------------------------- Odometry
od = read("rt/utlidar/robot_odom")
if od:
    print(f"\n## rt/utlidar/robot_odom — {len(od)} samples @ {S['topics']['rt/utlidar/robot_odom']['hz']:.1f} Hz")
    p=np.array([[s.pose.pose.position.x,s.pose.pose.position.y,s.pose.pose.position.z] for _,s in od])
    d=np.linalg.norm(np.diff(p,axis=0),axis=1).sum()
    print(f"  position x[{p[:,0].min():+.3f},{p[:,0].max():+.3f}] y[{p[:,1].min():+.3f},{p[:,1].max():+.3f}] z[{p[:,2].min():+.3f},{p[:,2].max():+.3f}] m")
    print(f"  path length travelled = {d:.3f} m")

# ---------------------------------------------------------------- SportModeState
sm = read("rt/sportmodestate")
if sm:
    print(f"\n## rt/sportmodestate — {len(sm)} samples")
    modes=set(s.mode for _,s in sm); gaits=set(s.gait_type for _,s in sm)
    bh=np.array([s.body_height for _,s in sm]); vel=np.array([s.velocity for _,s in sm])
    ro=np.array([s.range_obstacle for _,s in sm])
    print(f"  mode(s)={sorted(modes)}  gait(s)={sorted(gaits)}  error_code(s)={sorted(set(s.error_code for _,s in sm))}")
    print(f"  body_height {col(bh)}")
    print(f"  |velocity|  {col(np.linalg.norm(vel,axis=1))}")
    print(f"  range_obstacle front/… {col(ro)}")
print("\n" + "="*100)
