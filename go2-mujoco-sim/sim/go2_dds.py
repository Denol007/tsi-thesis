"""Shared DDS plumbing + the Unitree<->MuJoCo joint index mapping."""
import os, sys, math
sys.path.insert(0, os.environ.get("GO2_IDL", "/opt/go2/pkg"))
import numpy as np
from cyclonedds.domain import DomainParticipant
from cyclonedds.topic import Topic
from cyclonedds.pub import DataWriter
from cyclonedds.sub import DataReader
from cyclonedds.core import Qos, Policy
from cyclonedds.util import duration
from cyclonedds.internal import InvalidSample

from unitree_sdk2py.idl.unitree_go.msg.dds_ import (
    LowState_, LowCmd_, SportModeState_, IMUState_, MotorState_, MotorCmd_,
    BmsState_, WirelessController_, TimeSpec_, PathPoint_)
from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_, PointField_, Imu_
from unitree_sdk2py.idl.std_msgs.msg.dds_ import Header_
from unitree_sdk2py.idl.builtin_interfaces.msg.dds_ import Time_
from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import (
    Quaternion_, Vector3_, Transform_, TransformStamped_)
from unitree_sdk2py.idl.tf2_msgs.msg.dds_ import TFMessage_

# ---------------------------------------------------------------------------
# Joint ordering.
# Unitree LowState.motor_state is  FR, FL, RR, RL  (hip, thigh, calf each).
# MuJoCo Menagerie go2.xml is      FL, FR, RL, RR.
# Getting this wrong silently mirrors the robot left-to-right, so it is
# centralised here and used by every direction of the bridge.
# ---------------------------------------------------------------------------
UNITREE_JOINTS = ["FR_hip", "FR_thigh", "FR_calf",
                  "FL_hip", "FL_thigh", "FL_calf",
                  "RR_hip", "RR_thigh", "RR_calf",
                  "RL_hip", "RL_thigh", "RL_calf"]
MJ_JOINTS      = ["FL_hip", "FL_thigh", "FL_calf",
                  "FR_hip", "FR_thigh", "FR_calf",
                  "RL_hip", "RL_thigh", "RL_calf",
                  "RR_hip", "RR_thigh", "RR_calf"]
U2M = np.array([MJ_JOINTS.index(j) for j in UNITREE_JOINTS])   # unitree idx -> mujoco idx
M2U = np.array([UNITREE_JOINTS.index(j) for j in MJ_JOINTS])   # mujoco idx  -> unitree idx

FOOT_GEOMS = ["FR", "FL", "RR", "RL"]      # already in Unitree order

BEST_EFFORT = Qos(Policy.Reliability.BestEffort, Policy.History.KeepLast(4))
RELIABLE    = Qos(Policy.Reliability.Reliable(duration(milliseconds=100)),
                  Policy.History.KeepLast(4))


def participant():
    return DomainParticipant()


def writer(dp, name, typ, qos=None):
    return DataWriter(dp, Topic(dp, name, typ), qos=qos or BEST_EFFORT)


def reader(dp, name, typ, qos=None):
    return DataReader(dp, Topic(dp, name, typ), qos=qos or BEST_EFFORT)


def take(rd, n=10):
    """reader.take() without the InvalidSample entries.

    When a remote writer goes away (an RPC client or the remote exits), take()
    hands back an InvalidSample carrying only the instance state -- no fields.
    Reading .header off one is an AttributeError that kills the main loop.
    """
    return [s for s in rd.take(N=n) if not isinstance(s, InvalidSample)]


def zero_motor_state():
    return MotorState_(mode=0, q=0.0, dq=0.0, ddq=0.0, tau_est=0.0, q_raw=0.0,
                       dq_raw=0.0, ddq_raw=0.0, temperature=0, lost=0, reserve=[0, 0])


def zero_bms(soc=85):
    return BmsState_(version_high=1, version_low=0, status=0, soc=soc, current=-1200,
                     cycle=12, bq_ntc=[26, 25], mcu_ntc=[29, 28],
                     cell_vol=[3900]*10 + [0]*5)


def empty_path():
    """SportModeState_ carries a fixed 10-slot planned-path array."""
    return [PathPoint_(t_from_start=0.0, x=0.0, y=0.0, yaw=0.0, vx=0.0, vy=0.0, vyaw=0.0)
            for _ in range(10)]


def quat_to_rpy(w, x, y, z):
    sinr = 2*(w*x + y*z); cosr = 1 - 2*(x*x + y*y)
    roll = math.atan2(sinr, cosr)
    sinp = 2*(w*y - z*x)
    pitch = math.copysign(math.pi/2, sinp) if abs(sinp) >= 1 else math.asin(sinp)
    siny = 2*(w*z + x*y); cosy = 1 - 2*(y*y + z*z)
    yaw = math.atan2(siny, cosy)
    return roll, pitch, yaw


# Unitree wireless-remote key bitmask (matches xKeySwitch in unitree_sdk2)
KEYS = {"R1":0, "L1":1, "start":2, "select":3, "R2":4, "L2":5, "F1":6, "F2":7,
        "A":8, "B":9, "X":10, "Y":11, "up":12, "right":13, "down":14, "left":15}


def make_pointcloud(pts, frame_id, sec, nanosec, intensity=None):
    """XYZI PointCloud2 with the same 32-byte stride the real L1 publishes."""
    n = len(pts)
    step = 32
    buf = np.zeros((n, step), dtype=np.uint8)
    xyz = np.ascontiguousarray(pts[:, :3], dtype=np.float32)
    buf[:, 0:12] = xyz.view(np.uint8).reshape(n, 12)
    inten = (np.full(n, 100.0, dtype=np.float32) if intensity is None
             else np.ascontiguousarray(intensity, dtype=np.float32))
    buf[:, 16:20] = inten.view(np.uint8).reshape(n, 4)
    fields = [
        PointField_(name="x", offset=0, datatype=7, count=1),
        PointField_(name="y", offset=4, datatype=7, count=1),
        PointField_(name="z", offset=8, datatype=7, count=1),
        PointField_(name="intensity", offset=16, datatype=7, count=1),
    ]
    return PointCloud2_(
        header=Header_(stamp=Time_(sec=sec, nanosec=nanosec), frame_id=frame_id),
        height=1, width=n, fields=fields, is_bigendian=False,
        point_step=step, row_step=step*n, data=buf.reshape(-1).tolist(), is_dense=True)


def tf_msg(sec, nanosec, frames):
    """frames: [(parent, child, (x,y,z), (w,x,y,z))] -> tf2_msgs/TFMessage.

    RViz cannot place a point cloud without a frame tree, so the sim publishes
    odom -> base_link -> utlidar_lidar on rt/tf (the DDS name for ROS2 /tf).
    """
    out = []
    for parent, child, t, q in frames:
        out.append(TransformStamped_(
            header=Header_(stamp=Time_(sec=sec, nanosec=nanosec), frame_id=parent),
            child_frame_id=child,
            transform=Transform_(
                translation=Vector3_(x=float(t[0]), y=float(t[1]), z=float(t[2])),
                rotation=Quaternion_(w=float(q[0]), x=float(q[1]),
                                     y=float(q[2]), z=float(q[3])))))
    return TFMessage_(transforms=out)
