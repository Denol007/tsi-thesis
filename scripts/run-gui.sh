#!/usr/bin/env bash
# RViz2 + the Tk remote as separate windows on one X desktop, opened with a
# native VNC client (macOS Screen Sharing) -- no browser.
#
# Not XQuartz: RViz's Ogre renderer cannot create a GL window over XQuartz
# indirect GLX ("Unable to create the rendering window after 100 tries"), even
# though plain X11 clients work. So the desktop runs on Xvfb + llvmpipe here.
#
# VNC is published on 127.0.0.1 only. Do not change that to 0.0.0.0 -- it would
# put a remote desktop of this machine on your LAN.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NET=go2net; VNC=${VNC_PORT:-5900}; PW=${VNC_PASSWORD:-go2}
docker ps --filter name=go2-sim --format '{{.Names}}' | grep -q go2-sim \
  || { echo "sim not running — scripts/run-sim.sh"; exit 1; }
docker rm -f go2-gui go2-rcwin >/dev/null 2>&1 || true
DDS='<CycloneDDS><Domain Id="any"><General><Interfaces><NetworkInterface autodetermine="true"/></Interfaces></General></Domain></CycloneDDS>'
docker run -d --name go2-gui --network "$NET" --platform linux/arm64 \
  -p "127.0.0.1:${VNC}:5900" -p 127.0.0.1:6080:6080 \
  -e VNC_PASSWORD="$PW" -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e CYCLONEDDS_URI="$DDS" \
  -v "$ROOT/sim/rviz":/cfg:ro go2-rviz:gui >/dev/null
for i in $(seq 1 40); do docker exec go2-gui bash -lc 'xdpyinfo -display :99 >/dev/null 2>&1' && break; sleep 1; done
docker run -d --name go2-rcwin --network "$NET" --platform linux/arm64 \
  -e DISPLAY=go2-gui:99 -e CYCLONEDDS_URI="$DDS" \
  -e GO2_IDL=/opt/go2/pkg -e PYTHONPATH=/opt/go2/sim:/opt/go2/pkg \
  -v "$ROOT/sim":/opt/go2/sim:ro -v "$ROOT/pkg":/opt/go2/pkg:ro \
  go2-sim:tk python3 /opt/go2/sim/native/rc_tk.py >/dev/null
sleep 5
echo "gui up   vnc://localhost:${VNC}   password: ${PW}"
[ "$(uname -s)" = "Darwin" ] && open "vnc://localhost:${VNC}" 2>/dev/null || true
