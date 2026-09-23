#!/bin/bash
# RViz2 on the simulated Go2 bus, viewed in a browser.
#
# Two constraints forced this shape:
#  * RViz's Ogre renderer cannot create a GL window over XQuartz indirect GLX
#    ("Unable to create the rendering window after 100 tries"), so it renders to
#    a virtual X server with llvmpipe software GL and is served over noVNC.
#  * The native (mjpython) sim binds DDS to lo0 so it never reaches the LAN the
#    real robot is on, and Docker Desktop on macOS cannot bridge host-loopback
#    DDS into a container -- so RViz and the sim both live on go2net.
set -euo pipefail
BK="$(cd "$(dirname "$0")/.." && pwd)"
NET=go2net
PORT=${RVIZ_PORT:-6080}

docker network inspect "$NET" >/dev/null 2>&1 || docker network create "$NET" >/dev/null
docker ps --filter name=go2-sim --format '{{.Names}}' | grep -q go2-sim \
  || { echo "sim not running — start it with tools/07-sim.sh up"; exit 1; }

docker rm -f go2-rviz >/dev/null 2>&1 || true
docker run -d --name go2-rviz --network "$NET" --platform linux/arm64 \
  -p "${PORT}:6080" \
  -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  -e CYCLONEDDS_URI='<CycloneDDS><Domain Id="any"><General><Interfaces><NetworkInterface autodetermine="true"/></Interfaces></General></Domain></CycloneDDS>' \
  -v "$BK/sim/rviz":/cfg:ro \
  go2-rviz:novnc >/dev/null
echo "RViz starting..."
echo "  open  http://localhost:${PORT}/vnc.html?autoconnect=1&resize=scale"
echo "  logs  docker logs -f go2-rviz"
echo "  stop  docker rm -f go2-rviz"
