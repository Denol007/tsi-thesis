#!/bin/bash
# Go2 MuJoCo simulation stack.
#
#   07-sim.sh up          sim + RC GUI (http://localhost:8080)
#   07-sim.sh sim         simulator only
#   07-sim.sh rc          RC controller GUI only
#   07-sim.sh monitor     print live DDS rates from the sim
#   07-sim.sh userland    Go2 userland container attached to the sim bus
#   07-sim.sh down        stop everything
#
# Everything runs on the dedicated `go2net` network. That is deliberate: DDS
# discovery is multicast and on the default bridge it finds every other container
# on the host -- during development this stack discovered the host's unrelated
# ROS 2 turtlesim nodes.
set -euo pipefail
BK="$(cd "$(dirname "$0")/.." && pwd)"
NET=go2net
SIM_IMG=${SIM_IMG:-go2-sim:latest}
EMU_IMG=${EMU_IMG:-go2-emu:latest}
RC_PORT=${RC_PORT:-8080}
VIEW_PORT=${VIEW_PORT:-8081}
VIEW_IMG=${VIEW_IMG:-go2-sim:viewer}

docker network inspect "$NET" >/dev/null 2>&1 || docker network create "$NET" >/dev/null

MOUNTS=(-v "$BK/sim":/opt/go2/sim:ro
        -v "$BK/sensors/pkg":/opt/go2/pkg:ro
        -v "$BK/emulation/dds":/opt/go2/dds:ro)
ENVS=(-e GO2_IDL=/opt/go2/pkg
      -e CYCLONEDDS_URI=file:///opt/go2/dds/cyclonedds-sim.xml
      -e PYTHONPATH=/opt/go2/sim:/opt/go2/pkg)

case "${1:-up}" in
  sim)
    exec docker run --rm -it --name go2-sim --network "$NET" --platform linux/arm64 \
      "${MOUNTS[@]}" "${ENVS[@]}" "$SIM_IMG" \
      python3 /opt/go2/sim/go2_sim.py --scene /opt/go2/sim/model/go2_scene.xml "${@:2}"
    ;;
  rc)
    exec docker run --rm -it --name go2-rc --network "$NET" --platform linux/arm64 \
      -p "${RC_PORT}:8080" "${MOUNTS[@]}" "${ENVS[@]}" "$SIM_IMG" \
      python3 /opt/go2/sim/rc/rc_server.py
    ;;
  viewer)
    exec docker run --rm -it --name go2-view --network "$NET" --platform linux/arm64 \
      -p "${VIEW_PORT}:8081" "${MOUNTS[@]}" "${ENVS[@]}" -e MUJOCO_GL=osmesa "$VIEW_IMG" \
      python3 /opt/go2/sim/viewer.py "${@:2}"
    ;;
  up)
    docker rm -f go2-sim go2-rc go2-view >/dev/null 2>&1 || true
    docker run -d --name go2-sim --network "$NET" --platform linux/arm64 \
      "${MOUNTS[@]}" "${ENVS[@]}" "$SIM_IMG" \
      python3 /opt/go2/sim/go2_sim.py --scene /opt/go2/sim/model/go2_scene.xml "${@:2}" >/dev/null
    docker run -d --name go2-rc --network "$NET" --platform linux/arm64 \
      -p "${RC_PORT}:8080" "${MOUNTS[@]}" "${ENVS[@]}" "$SIM_IMG" \
      python3 /opt/go2/sim/rc/rc_server.py >/dev/null
    docker run -d --name go2-view --network "$NET" --platform linux/arm64 \
      -p "${VIEW_PORT}:8081" "${MOUNTS[@]}" "${ENVS[@]}" -e MUJOCO_GL=osmesa "$VIEW_IMG" \
      python3 /opt/go2/sim/viewer.py >/dev/null
    sleep 5
    echo "sim + viewer + RC up."
    echo "  GUI    : http://localhost:${RC_PORT}   (3D view + remote)"
    echo "  logs   : docker logs -f go2-sim   /   docker logs -f go2-rc"
    echo "  stop   : $0 down"
    ;;
  monitor)
    exec docker run --rm -it --name go2-mon --network "$NET" --platform linux/arm64 \
      "${MOUNTS[@]}" "${ENVS[@]}" "$SIM_IMG" \
      python3 /opt/go2/sim/monitor.py "${@:2}"
    ;;
  userland)
    exec docker run --rm -it --name go2-userland --network "$NET" --platform linux/arm64 \
      -v "$BK/sensors/pkg":/opt/go2/pkg:ro -v "$BK/emulation/dds":/opt/go2/dds:ro \
      -v "$BK/emulation/dds/cyclonedds-noshm-container.xml":/unitree/etc/cyclonedds.xml:ro \
      "$EMU_IMG" bash -l
    ;;
  down)
    docker rm -f go2-sim go2-rc go2-view go2-mon go2-userland >/dev/null 2>&1 || true
    echo "stopped."
    ;;
  *) echo "usage: $0 {up|sim|rc|viewer|monitor|userland|down}"; exit 1 ;;
esac
