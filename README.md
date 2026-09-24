# go2-mujoco-sim

A Unitree Go2 simulator that speaks the robot's own DDS protocol. The real
Unitree userland, `go2_ros2_sdk` and RViz2 all talk to it without knowing it
isn't a robot.

```
  RC remote (Tk or web)            MuJoCo physics + MuJoCo-LiDAR
  rt/wirelesscontroller ─────────► go2_sim.py ──────► rt/lowstate       500 Hz
        50 Hz                          ▲              rt/sportmodestate 500 Hz
                                       │              rt/utlidar/imu    200 Hz
                        rt/lowcmd ─────┘              rt/utlidar/cloud   15 Hz
                                                      rt/tf              50 Hz
                                                            │
                                                            ▼
                                            ROS 2 (rmw_cyclonedds) · RViz2
                                            /lowstate /utlidar/cloud /tf ...
```

## Quick start (native windows, no browser)

```bash
scripts/setup.sh --native   # CycloneDDS + venv (macOS)
scripts/run-native.sh       # MuJoCo viewer app + Python Tk remote
```

Three real windows: MuJoCo's own viewer, the RC remote, and a telemetry panel
showing every value the robot publishes — 12 motors (q/dq/tau/temp), IMU with a
unit-norm check, foot contact, BMS, LiDAR frame stats and body pose. Nothing in
a browser.
DDS is pinned to `lo0`, so the simulated topics never reach the LAN a real Go2
might be on.

## Alternative: containers, web remote and RViz

```bash
scripts/setup.sh            # build docker images
scripts/run-sim.sh          # sim + web remote  -> http://localhost:8080
scripts/run-gui.sh          # RViz2 + Tk remote -> vnc://localhost:5900  (pw: go2)
scripts/stop.sh
```

RViz needs the containerised sim: the native sim's loopback bus is unreachable
from containers on Docker Desktop for macOS, so the native window and RViz are
mutually exclusive. `make monitor` prints live DDS rates either way.

## What it publishes

| topic | rate | type |
|---|---|---|
| `rt/lowstate` | 500 Hz | `unitree_go/LowState` — 20 motors, IMU, foot force, BMS |
| `rt/sportmodestate` | 500 Hz | `unitree_go/SportModeState` |
| `rt/utlidar/imu` | 200 Hz | `sensor_msgs/Imu` |
| `rt/utlidar/cloud` | 15 Hz | `sensor_msgs/PointCloud2`, ~2500 pts/frame |
| `rt/tf` | 50 Hz | `tf2_msgs/TFMessage` — `odom → base_link → utlidar_lidar` |
| `rt/lowcmd` | in | torque/PD commands, applied to the model |
| `rt/wirelesscontroller` | in | RC sticks + key bitmask |

Verified against ROS 2 Humble with `rmw_cyclonedds`: `ros2 topic list` shows
`/lowstate [unitree_go/msg/LowState]`, `/utlidar/cloud [sensor_msgs/msg/PointCloud2]`
and the rest; `ros2 topic hz /utlidar/cloud` reports 14.7 Hz.

## RC modes and key combos

Behaviour names follow Unitree's `SportClient` API. Combos are defined in one
table at the top of `sim/behaviors.py` — remap freely.

| combo | behaviour |
|---|---|
| `L2+B` / `L2+A` / `L2+↑` | Damp · StandDown · StandUp |
| `START` / `L2+X` | BalanceStand · Pose (sticks drive roll/pitch/yaw/height) |
| `L1+↑ → ← ↓` | Walk · Run · Endurance · Stair gait |
| `L2+Y` | RecoveryStand |
| `L1+A B X Y` | Hello · Sit · RiseSit · Stretch |
| `R1+A B X Y` | WiggleHips · Dance1 · Dance2 · Heart |
| `R2+A B Y` | Scrape · Pounce · FrontJump |

Shoulder buttons **latch** (one mouse pointer can't hold L2 and click A), and
release automatically once the combo fires.

Pose control measures ±20° roll, ±21° pitch, body height 0.23–0.38 m.

## Known limitations

* **The gait controller is a Raibert trot, not Unitree's.** It is stable
  indefinitely and tracks direction, but under-tracks speed (+0.6 cmd → ≈0.46 m/s)
  and has no terrain adaptation. For realistic locomotion drive `rt/lowcmd` from a
  trained policy — the sim prefers external `lowcmd` over its own gait whenever
  one arrives within 0.5 s.
* **No free-standing rear-leg balance.** Sit works (28° pitch, four feet down);
  lifting the front paws while staying up does not. That is an unstable
  equilibrium needing contact-level closed-loop control, which joint-position PD
  cannot hold. Measured: 0.00 s upright across 36 gain/target combinations.
* **No camera.** `rt/frontvideostream` is not simulated.
* LiDAR sees world geometry only (geom group 0), so a second simulated robot
  would be invisible to it.

## Gotchas worth knowing

1. **Joint order differs.** Unitree is `FR, FL, RR, RL`; Menagerie is
   `FL, FR, RL, RR`. Getting it wrong silently mirrors the robot left↔right.
   Centralised as `U2M`/`M2U` in `sim/go2_dds.py`.
2. **The thigh rotates about +y**, so +θ moves the foot toward **−x**. Assuming
   otherwise makes the robot walk backwards for a forward command.
3. **Restrict the LiDAR to geom group 0.** Otherwise every ray terminates on the
   robot's own body within ~0.14 m — and tracing those meshes is ~50× slower
   (93 ms vs 1.7 ms for 11 520 rays). `mj_multiRay` returns **−1** for a miss, so
   filter on distance, never on the point's norm.
4. **`<SharedMemory>` breaks CycloneDDS here.** These builds have no iceoryx, so
   the unknown element makes participant creation fail with a bare
   `DDS_RETCODE_ERROR`.
5. **RViz's TF listener subscribes RELIABLE.** A best-effort `/tf` writer is
   QoS-incompatible and RViz silently shows nothing.
6. **DDS discovery is multicast and ignores container boundaries.** Everything
   runs on a dedicated `go2net` network; on the default bridge this stack
   discovered unrelated ROS 2 nodes elsewhere on the host.

## Scripts

| script | what it does |
|---|---|
| `setup.sh [--native\|--docker\|--all]` | fetch deps, patch the MJCF, assemble the IDL package, build images / venv |
| `run-native.sh [sim\|rc\|telemetry\|both]` | **default** — MuJoCo viewer + Tk remote + telemetry window, no browser |
| `run-sim.sh [monitor\|stop]` | containerised sim + MJPEG viewer + web remote |
| `run-gui.sh` | RViz2 + Tk remote as windows on one desktop, over VNC |
| `stop.sh` | stop everything, native and containers |
| `preflight.sh` | verify no images, captures, keys or robot identifiers are tracked |
| `publish.sh [name] [--public]` | create the GitHub repo and push; runs preflight first |
| `backup-robot.sh user@host` | image a **physical** Go2's eMMC over SSH |
| `record-robot.sh user@host [secs]` | record a physical Go2's DDS bus and pull it back |

`make` targets mirror these: `make run`, `make web`, `make monitor`,
`make preflight`, `make publish`, `make backup ROBOT=...`, `make record ROBOT=...`.

## Layout

```
scripts/     setup and launch
sim/         simulator, DDS bridge, behaviours, remote, RViz config
sim/native/  macOS mjpython viewer + Tk remote
idl/         four message types unitree_sdk2py doesn't ship
tools/       robot backup / QEMU / container-emulation helpers (01–08)
```

`tools/` are for working with a *physical* Go2 — imaging its eMMC, booting the
rootfs under QEMU, running the real Unitree userland in a container against
recorded DDS traffic. They are not needed for the simulator.

See `THIRD_PARTY.md` for licences. Robot images and sensor captures are
deliberately excluded — see `.gitignore`.
