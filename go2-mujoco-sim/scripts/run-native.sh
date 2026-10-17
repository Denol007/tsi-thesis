#!/usr/bin/env bash
# Native macOS windows: real MuJoCo viewer (mjpython) + Tk remote.
#
# mjpython is required on macOS -- the GUI must own the main thread.
# DDS is pinned to lo0 so the simulated rt/lowstate etc. never reach the LAN a
# real Go2 might be on. That also means containers cannot see this bus, so RViz
# and this mode are mutually exclusive.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
N="$ROOT/native"
[ -x "$N/venv/bin/mjpython" ] || { echo "run scripts/setup.sh --native first"; exit 1; }
export GO2_IDL="$ROOT/pkg"
export PYTHONPATH="$ROOT/sim:$ROOT/pkg"
export CYCLONEDDS_HOME="$N/cyclonedds"
export DYLD_LIBRARY_PATH="$N/cyclonedds/lib:${DYLD_LIBRARY_PATH:-}"
export CYCLONEDDS_URI="file://$ROOT/sim/native/cyclonedds-native.xml"
# The front camera renders offscreen from the physics thread, which under mjpython
# is NOT the main thread. A GLFW context there kills the process ('NSWindow
# should only be instantiated on the main thread'); CGL works on any thread.
# The viewer window does not use this setting.
export MUJOCO_GL=cgl
case "${1:-both}" in
  sim)       exec "$N/venv/bin/mjpython" "$ROOT/sim/native/go2_sim_native.py" "${@:2}" ;;
  rc)        exec "$N/venv/bin/python"   "$ROOT/sim/native/rc_tk.py" ;;
  telemetry) exec "$N/venv/bin/python"   "$ROOT/sim/native/telemetry_tk.py" ;;
  *)   # three windows: remote, telemetry, and the MuJoCo viewer on the main
       # thread. Closing the viewer takes the other two down with it.
       "$N/venv/bin/python" "$ROOT/sim/native/rc_tk.py" &        RC=$!
       "$N/venv/bin/python" "$ROOT/sim/native/telemetry_tk.py" & TM=$!
       trap 'kill $RC $TM 2>/dev/null || true' EXIT
       "$N/venv/bin/mjpython" "$ROOT/sim/native/go2_sim_native.py" --show-lidar "${@:2}" ;;
esac
