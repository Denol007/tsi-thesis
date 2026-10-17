#!/usr/bin/env bash
# Containerised simulator + MJPEG viewer + web remote.
#   run-sim.sh            start
#   run-sim.sh monitor    live DDS rates/values
#   run-sim.sh stop
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NET=go2net; RC_PORT=${RC_PORT:-8080}; VIEW_PORT=${VIEW_PORT:-8081}
docker network inspect "$NET" >/dev/null 2>&1 || docker network create "$NET" >/dev/null
M=(-v "$ROOT/sim":/opt/go2/sim:ro -v "$ROOT/pkg":/opt/go2/pkg:ro)
E=(-e GO2_IDL=/opt/go2/pkg -e PYTHONPATH=/opt/go2/sim:/opt/go2/pkg
   -e CYCLONEDDS_URI=file:///opt/go2/sim/dds/cyclonedds-sim.xml)
case "${1:-up}" in
  monitor) exec docker run --rm -it --network "$NET" --platform linux/arm64 \
             "${M[@]}" "${E[@]}" go2-sim:latest python3 /opt/go2/sim/monitor.py ;;
  stop|down) docker rm -f go2-sim go2-view go2-rc >/dev/null 2>&1 || true; echo stopped ;;
  *)
    docker rm -f go2-sim go2-view go2-rc >/dev/null 2>&1 || true
    docker run -d --name go2-sim  --network "$NET" --platform linux/arm64 "${M[@]}" "${E[@]}" \
      go2-sim:latest python3 /opt/go2/sim/go2_sim.py \
      --scene /opt/go2/sim/model/go2_scene.xml "${@:2}" >/dev/null
    docker run -d --name go2-view --network "$NET" --platform linux/arm64 -p "${VIEW_PORT}:8081" \
      "${M[@]}" "${E[@]}" -e MUJOCO_GL=osmesa \
      go2-sim:viewer python3 /opt/go2/sim/viewer.py >/dev/null 2>&1 || true
    docker run -d --name go2-rc   --network "$NET" --platform linux/arm64 -p "${RC_PORT}:8080" \
      "${M[@]}" "${E[@]}" go2-sim:latest python3 /opt/go2/sim/rc/rc_server.py >/dev/null
    sleep 3
    echo "sim up"
    echo "  web remote + 3D view : http://localhost:${RC_PORT}"
    echo "  logs                 : docker logs -f go2-sim"
    ;;
esac
