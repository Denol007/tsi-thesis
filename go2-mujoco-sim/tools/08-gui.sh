#!/bin/bash
# Native-window GUI: RViz2 + the Tk remote as separate windows on one X desktop,
# opened with macOS Screen Sharing.app (not a browser).
#
# Why not XQuartz: RViz's Ogre renderer cannot create a GL window over XQuartz
# indirect GLX ("Unable to create the rendering window after 100 tries"), while
# plain X11 clients (xeyes) work fine. So the desktop lives in the container on
# Xvfb + llvmpipe and is mirrored out over VNC.
set -euo pipefail
BK="$(cd "$(dirname "$0")/.." && pwd)"
NET=go2net
VNC=${VNC_PORT:-5900}

docker network inspect "$NET" >/dev/null 2>&1 || docker network create "$NET" >/dev/null
docker ps --filter name=go2-sim --format '{{.Names}}' | grep -q go2-sim \
  || { echo "sim not running — tools/07-sim.sh up"; exit 1; }

docker rm -f go2-gui go2-rcwin >/dev/null 2>&1 || true

DDS='<CycloneDDS><Domain Id="any"><General><Interfaces><NetworkInterface autodetermine="true"/></Interfaces></General></Domain></CycloneDDS>'

docker run -d --name go2-gui --network "$NET" --platform linux/arm64 \
  -p "127.0.0.1:${VNC}:5900" -p 127.0.0.1:6080:6080 \
  -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  -e CYCLONEDDS_URI="$DDS" \
  -v "$BK/sim/rviz":/cfg:ro \
  go2-rviz:novnc >/dev/null

for i in $(seq 1 40); do
  docker exec go2-gui bash -lc 'xdpyinfo -display :99 >/dev/null 2>&1' && break
  sleep 1
done

# the remote, as its own window on the same desktop
docker run -d --name go2-rcwin --network "$NET" --platform linux/arm64 \
  -e DISPLAY=go2-gui:99 \
  -e CYCLONEDDS_URI="$DDS" \
  -e GO2_IDL=/opt/go2/pkg -e PYTHONPATH=/opt/go2/sim:/opt/go2/pkg \
  -v "$BK/sim":/opt/go2/sim:ro -v "$BK/sensors/pkg":/opt/go2/pkg:ro \
  go2-sim:tk python3 /opt/go2/sim/native/rc_tk.py >/dev/null

sleep 6
echo "GUI up — opening macOS Screen Sharing"
echo "  vnc://localhost:${VNC}     password: ${VNC_PASSWORD:-go2}"
open "vnc://localhost:${VNC}" 2>/dev/null || echo "  open it manually: Finder > Go > Connect to Server"
