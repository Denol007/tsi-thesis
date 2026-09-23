# Go2 MuJoCo simulator + RC emulator

A physics-backed Go2 that speaks the robot's own DDS protocol, so the Unitree
userland, the recorded-capture tooling and `go2_ros2_sdk` all see a plausible
robot with no hardware attached.

```
  RC GUI (browser)                 MuJoCo physics + MuJoCo-LiDAR
  rt/wirelesscontroller  ───────►  go2_sim.py  ──────►  rt/lowstate      500 Hz
       50 Hz                            ▲               rt/sportmodestate 500 Hz
                                        │               rt/utlidar/imu    200 Hz
                          rt/lowcmd ────┘               rt/utlidar/cloud   15 Hz
                                                                │
                            all on the `go2net` docker network  │
                                                                ▼
                                    ROS 2 (rmw_cyclonedds) / go2_ros2_sdk
                                    /lowstate /utlidar/cloud /utlidar/imu ...
```

## Run

```bash
tools/07-sim.sh up          # simulator + RC GUI on http://localhost:8080
tools/07-sim.sh monitor     # live rates and values off the bus
tools/07-sim.sh userland    # the real Go2 rootfs container, same bus
tools/07-sim.sh down
```

RC: left stick forward/strafe, right stick yaw, **A** stand, **B** damp/lie,
**START** walk. Keyboard `WASD` + arrows also work.

## Verified

| | |
|---|---|
| physics | 500.0 Hz `rt/lowstate`, realtime factor 1.00 |
| LiDAR | 14.7 Hz, ~2500 pts/frame (real L1 capture: 1364–2365) |
| IMU | 166 Hz measured on the wire, `\|quat\|` = 1.0000 |
| RC | browser click **A** → sim `walk`→`stand`, base z 0.225→0.248 m |
| ROS 2 | `rmw_cyclonedds` sees `/lowstate [unitree_go/msg/LowState]`, `/lowcmd`, `/sportmodestate`, `/utlidar/cloud [sensor_msgs/msg/PointCloud2]`, `/utlidar/imu [sensor_msgs/msg/Imu]`, `/wirelesscontroller` |
| ROS 2 decode | `ros2 topic echo /utlidar/imu` returns real values; `/utlidar/cloud` 14.68 Hz, width 2534, `frame_id: utlidar_lidar` |

## Three things that will bite you

**1. Joint order differs between Unitree and Menagerie.**
Unitree `motor_state` is `FR, FL, RR, RL`; Menagerie `go2.xml` is `FL, FR, RL, RR`.
Getting it wrong silently mirrors the robot left↔right. The mapping lives in one
place, `U2M` / `M2U` in `go2_dds.py`, and every direction of the bridge uses it.

**2. The LiDAR must be restricted to geom group 0.**
The robot's collision geoms are group 3 and its visual meshes group 2. Without
`args={"geomgroup": [1,0,0,0,0,0]}` every ray terminates on the robot's own body
within ~0.14 m — and tracing those dense meshes is ~50× slower (93 ms vs 1.7 ms
for 11 520 rays). Also: `mj_multiRay` returns **−1** for a miss, so filter on
distance, never on the point's norm.

**3. `<SharedMemory>` breaks the sim's CycloneDDS.**
This image builds CycloneDDS without iceoryx, so that config element is unknown
and participant creation dies with a bare `DDS_RETCODE_ERROR`. `cyclonedds-sim.xml`
omits it. The Go2 userland container uses a *different* config
(`cyclonedds-noshm-container.xml`) which overrides `/unitree/etc/cyclonedds.xml`
for the same reason — RouDi will not start under Docker Desktop.

## Honest limitations

* **The gait controller is crude.** `Gait` in `go2_sim.py` is a hand-written trot
  that produces believable joint motion, alternating foot contacts and ground
  reaction — enough to exercise the whole pipeline — but it does **not** track the
  commanded velocity. Walking forward at `ly=0.8` the body drifts and yaws
  (observed ~0.1–0.2 m/s in the wrong direction). This is not Unitree's controller
  and makes no claim to match it. For real locomotion, drive `rt/lowcmd` from an
  external policy (the sim already prefers external `lowcmd` over the built-in
  gait whenever one arrives within 0.5 s) or drop in a trained RL policy.
* **No camera.** `rt/frontvideostream` is not simulated. The real robot did not
  publish it during the capture either — the Go2 only encodes video when a WebRTC
  client subscribes.
* **`go2_ros2_sdk` was verified at the DDS/ROS 2 topic level**, not by building
  their full stack (heavy: nav2, SLAM, torch). That is the layer `CONN_TYPE=cyclonedds`
  actually uses, so the interop that matters is proven — but their nodes have not
  been run against this sim.
* Their `robot.launch.py` compares `conn_type != "cyclonedx"` (a typo for
  `cyclonedds`), which affects `conn_mode` selection. Worth knowing before you debug.
* The LiDAR sees world geometry only, so a second simulated robot would be invisible
  to it.
