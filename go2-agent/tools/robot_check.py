#!/usr/bin/env python3
"""First contact with the real Go2: does everything the agent needs arrive?
Nothing here moves the robot.

  scripts/run-tool.sh tools/robot_check.py                  # interface from config/robot.yaml
  scripts/run-tool.sh tools/robot_check.py --interface en7

Checks, in order, and says what to do when one fails:
  1. the network interface exists and has a 192.168.123.x address
  2. the robot answers on that network (ping 192.168.123.161)
  3. rt/sportmodestate arrives: mode, pose, body height
  4. rt/utlidar/cloud arrives: rate, frame, point count, free space each way
  5. the front camera gives a frame (saved under runs/robot-check/)
The LiDAR frame and the camera picture are what still has to be calibrated
(lidar_mount in robot.yaml, the camera's FOV in go2agent/perception/camera.py).
"""
import argparse
import math
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ROBOT_IP = "192.168.123.161"
OK, BAD, WARN = "\033[32mOK\033[0m", "\033[31mFAIL\033[0m", "\033[33mWARN\033[0m"


def step(name: str, ok: bool | None, detail: str) -> bool:
    print(f"[{OK if ok else BAD if ok is False else WARN}] {name}: {detail}", flush=True)
    return bool(ok) or ok is None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "robot.yaml")
    ap.add_argument("--interface", help="overrides the config's interface")
    ap.add_argument("--seconds", type=float, default=3.0, help="how long to count LiDAR clouds")
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    iface = a.interface or cfg["interface"]

    # 1. interface
    out = subprocess.run(["ifconfig", iface], capture_output=True, text=True)
    if out.returncode != 0:
        ifs = subprocess.run(["ifconfig", "-l"], capture_output=True, text=True).stdout.split()
        step("interface", False, f"{iface!r} does not exist. Interfaces here: {' '.join(ifs)}. "
             "Plug the cable in, find the one that appears (often en5..en9 for a USB-C adapter), "
             "and set interface: in config/robot.yaml")
        return
    addrs = re.findall(r"inet (\d+\.\d+\.\d+\.\d+)", out.stdout)
    if not any(x.startswith("192.168.123.") for x in addrs):
        step("interface", False, f"{iface} has {addrs or 'no IPv4 address'}; it needs a static "
             "192.168.123.x (e.g. 192.168.123.222, mask 255.255.255.0, no router) in System "
             "Settings > Network > the adapter > Details > TCP/IP > Manually")
        return
    step("interface", True, f"{iface} {', '.join(addrs)}")

    # 2. ping
    p = subprocess.run(["ping", "-c", "2", "-t", "3", ROBOT_IP], capture_output=True, text=True)
    if not step("ping", p.returncode == 0, f"{ROBOT_IP} " + ("answers" if p.returncode == 0 else
                "does not answer: is the robot on, the cable in its Ethernet port, the address right?")):
        return

    # 3. state
    from go2agent.backend.go2 import BackendError, Go2Backend
    from go2agent import geometry as geo
    b = Go2Backend(interface=iface, domain=cfg.get("domain", 0),
                   lidar_mount=tuple(cfg.get("lidar_mount", (0.19, 0.0, 0.06)))).start()
    try:
        s = b.wait_connected(5.0)
    except BackendError as e:
        step("state", False, f"{e}. DDS sees nothing: check the interface name, and that no "
             "other program (the simulator, a second server) is running")
        return
    step("state", True, f"mode {s.mode}, standing {s.standing}, x {s.x:.2f} y {s.y:.2f} "
         f"yaw {s.yaw_deg:.0f}°, body height {s.body_height:.2f} m")

    # 4. lidar
    n, lock = [0], threading.Lock()

    def count(*_):
        with lock:
            n[0] += 1
    b.cloud_listeners.append(count)
    time.sleep(a.seconds)
    m = b._cloud
    if m is None:
        step("lidar", False, "no rt/utlidar/cloud at all; the L1 may be off (it starts with the "
             "robot) or the topic is named differently on this firmware")
    else:
        xy, age = b.obstacles()
        free = {d: geo.clearance(xy, d) for d in ("forward", "back", "left", "right")}
        step("lidar", None if m.header.frame_id not in ("odom", "utlidar_lidar") else True,
             f"{n[0] / a.seconds:.1f} clouds/s, frame {m.header.frame_id!r}, {m.width * m.height} points, "
             f"{len(xy)} could touch the body; free " +
             ", ".join(f"{d} {'>5' if math.isinf(v) else f'{v:.2f}'} m" for d, v in free.items()))
        print("       Put a box 1.0 m straight in front of the robot: 'free forward' should read about "
              "0.7 m (the distance from the body's front). If not, lidar_mount needs measuring.")

    # 5. camera
    try:
        t0 = time.monotonic()
        f = b.capture()
        d = ROOT / "runs" / "robot-check"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{datetime.now():%Y%m%d-%H%M%S}.jpg"
        path.write_bytes(f.jpeg)
        step("camera", True, f"{f.width}x{f.height}, {len(f.jpeg) // 1024} KB in "
             f"{(time.monotonic() - t0) * 1000:.0f} ms -> {path}")
        if (f.width, f.height) != (1280, 720):
            step("camera", None, "not 1280x720 like the sim: go2agent/perception/camera.py assumes "
                 "that size and a 58° vertical FOV; distances from the camera will be off until calibrated")
    except Exception as e:
        step("camera", False, f"{type(e).__name__}: {e}")
    print("\nNothing was moved. Next: stand_up / a slight turn / one step, with the remote in hand.")


if __name__ == "__main__":
    main()
