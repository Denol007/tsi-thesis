#!/bin/bash
# Xvfb + x11vnc desktop. Listens on TCP so sibling containers can put their own
# windows on the same display (the RC remote does this), and exposes raw VNC on
# 5900 so macOS Screen Sharing.app can open it as a normal window -- no browser.
set -e
W=${VIEW_W:-1680}; H=${VIEW_H:-1050}
Xvfb :99 -screen 0 ${W}x${H}x24 -listen tcp -ac &
for i in $(seq 1 40); do xdpyinfo -display :99 >/dev/null 2>&1 && break; sleep 0.25; done
fluxbox -display :99 >/dev/null 2>&1 &
# macOS Screen Sharing.app refuses VNC "None" authentication, so set a password.
VNCPW=${VNC_PASSWORD:-go2}
mkdir -p /root/.vnc && x11vnc -storepasswd "$VNCPW" /root/.vnc/passwd >/dev/null 2>&1
x11vnc -display :99 -rfbauth /root/.vnc/passwd -forever -shared -quiet -rfbport 5900 >/dev/null 2>&1 &
websockify --web=/usr/share/novnc 6080 localhost:5900 >/dev/null 2>&1 &
source /opt/ros/humble/setup.bash
echo "[gui] VNC 5900 (password: ${VNC_PASSWORD:-go2}) · noVNC 6080 · X11 :99 open to siblings"
exec rviz2 -d /cfg/go2.rviz
