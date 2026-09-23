#!/usr/bin/env python3
"""Assemble the DDS message package.

unitree_sdk2py ships the Unitree types but not sensor_msgs/Imu, geometry_msgs/
Transform(Stamped) or tf2_msgs/TFMessage -- which are needed to decode the
LiDAR IMU and to publish a TF tree for RViz. Those four are in idl/ here and get
grafted into a copy of the SDK's idl tree.

The SDK's top-level __init__ imports its whole runtime, so the copy gets a stub
that exposes only `idl`.
"""
import shutil, sys
from pathlib import Path

sdk, extra, out = (Path(a) for a in sys.argv[1:4])
pkg = out / "unitree_sdk2py"
if out.exists():
    shutil.rmtree(out)
pkg.mkdir(parents=True)
shutil.copytree(sdk / "idl", pkg / "idl")
(pkg / "__init__.py").write_text('from . import idl\n__all__ = ["idl"]\n')

def graft(fname, relpkg, clsname):
    d = pkg / "idl" / relpkg
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(extra / fname, d / fname)
    init = d / "__init__.py"
    line = f"from .{fname[:-3]} import {clsname}\n"
    txt = init.read_text() if init.exists() else ""
    if line not in txt:
        init.write_text(txt + ("\n" if txt and not txt.endswith("\n") else "") + line)

graft("_Imu_.py",              "sensor_msgs/msg/dds_",   "Imu_")
graft("_Transform_.py",        "geometry_msgs/msg/dds_", "Transform_")
graft("_TransformStamped_.py", "geometry_msgs/msg/dds_", "TransformStamped_")

tf = pkg / "idl" / "tf2_msgs"
(tf / "msg" / "dds_").mkdir(parents=True, exist_ok=True)
(tf / "__init__.py").write_text("from . import msg\n")
(tf / "msg" / "__init__.py").write_text("from . import dds_\n")
graft("_TFMessage_.py", "tf2_msgs/msg/dds_", "TFMessage_")

top = pkg / "idl" / "__init__.py"
t = top.read_text()
if "tf2_msgs" not in t:
    t = t.replace("from . import builtin_interfaces, geometry_msgs, sensor_msgs, "
                  "std_msgs, unitree_go, unitree_api",
                  "from . import builtin_interfaces, geometry_msgs, sensor_msgs, "
                  "std_msgs, unitree_go, unitree_api, tf2_msgs")
    top.write_text(t)
print(f"[idl] package assembled -> {pkg}")
