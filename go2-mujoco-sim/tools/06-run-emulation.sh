#!/bin/bash
# Next emulation layer: run the Go2 userland in a native arm64 container with the
# recorded sensor bus replayed into it.
#
#   ./06-run-emulation.sh replay          # just the sensor replay (default)
#   ./06-run-emulation.sh shell           # interactive shell on the bus
#   ./06-run-emulation.sh module <name>   # replay + a real Unitree module
set -euo pipefail
BK="$(cd "$(dirname "$0")/.." && pwd)"
TAG="${TAG:-go2-rootfs:live}"
MODE="${1:-replay}"; shift || true
NAME="go2-emu"

docker image inspect "$TAG" >/dev/null 2>&1 || { echo "missing image $TAG (run tools/02)"; exit 1; }

COMMON=(--rm -it --platform linux/arm64 --hostname Unitree
        --shm-size=2g
        -v "$BK/sensors/capture/go2rec":/opt/go2/capture:ro
        -v "$BK/sensors/pkg":/opt/go2/pkg:ro
        -v "$BK/emulation/dds":/opt/go2/dds:ro
        -e CYCLONEDDS_URI=file:///opt/go2/dds/cyclonedds-container.xml
        -e GO2_IDL=/opt/go2/pkg
        -e LD_LIBRARY_PATH=/unitree/lib
        -e PYTHONPATH=/opt/go2/pkg)

start_roudi='(/unitree/sbin/iox-roudi >/tmp/roudi.log 2>&1 &) ; sleep 2'

case "$MODE" in
  replay)
    exec docker run "${COMMON[@]}" --name "$NAME" "$TAG" bash -lc \
      "python3 /opt/go2/dds/replay.py --dir /opt/go2/capture --loop $*"
    ;;
  shell)
    exec docker run "${COMMON[@]}" --name "$NAME-shell" "$TAG" bash -l
    ;;
  module)
    MOD="${1:?usage: 06-run-emulation.sh module <module-name>}"; shift || true
    exec docker run "${COMMON[@]}" --name "$NAME-$MOD" "$TAG" bash -lc \
      "$start_roudi
       python3 /opt/go2/dds/replay.py --dir /opt/go2/capture --loop \
           --exclude cloud_deskewed & sleep 3
       exec /unitree/module/$MOD/$MOD $*"
    ;;
  *) echo "unknown mode: $MODE"; exit 1 ;;
esac
