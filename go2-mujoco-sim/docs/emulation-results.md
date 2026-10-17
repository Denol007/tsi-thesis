# Emulation layer — verified results

## Layer 1: full-system QEMU (tools/04, 05)
Go2 rootfs booted with a virtio-capable Ubuntu kernel. Reaches multi-user,
sshd on port 2222. The stock RK3588S kernel cannot be used — it has no virtio.

## Layer 2: native arm64 container (tools/02b) + DDS replay (emulation/dds)
`go2-rootfs:live` / `go2-emu:latest`, 2.2 GB compressed, built by streaming a tar
from the running VM (walking the ext4 through Docker's virtiofs ran at ~70 MB/min;
the VM reads its own virtio-blk disk at ~39 MB/s).

### Replay
57 047 samples / 23 topics / 45.1 s, 1 323 msg/s, **0 dropped**.
Subscriber read back: lowstate 229 Hz, sportmodestate 180 Hz, utlidar/imu 141 Hz,
utlidar/cloud 15.1 Hz. Integrity: |quat| = 1.000000, |accel| = 9.472 m/s²,
pitch −5.14°, FR_thigh 1.2819 rad, cloud 1505 pts @ 0.14–3.99 m — all matching
the source capture.

### Real Unitree binaries on the replayed bus
`robot_state_service` starts and serves:
```
server started. name:config, enable proirity queue:0
server started. name:robot_state, enable proirity queue:0
```
and publishes `rt/api/robot_state/response`, `rt/api/config/response` on DDS.

Remaining errors are exactly the absent hardware: `tty open failure` / `serial
init error` (serial link to the motor MCU) and `master_service.sock`.

### Two things that had to be worked around
1. **iceoryx RouDi will not start under Docker Desktop.** `MEPOO__SEGMENT_COULD_
   NOT_APPLY_POSIX_RIGHTS_TO_SHARED_MEMORY` on tmpfs (no `CONFIG_TMPFS_POSIX_ACL`);
   backing /dev/shm with an ext4 volume fixes the ACL but then RouDi SIGBUSes
   memset-ing its 149 MB segment (not space — 823 GB / 6.8 GB RAM free).
   Fix: point `/unitree/etc/cyclonedds.xml` at the robot's own no-SHM variant.
   The modules then use network DDS and never need RouDi.
2. **DDS discovery leaks between containers.** On the default bridge the emulation
   discovered the host's other ROS 2 containers (`turtlesim`, `teleop_turtle`).
   Fix: a dedicated `go2net` bridge network. Always run the emulation there.
