#!/usr/bin/env bash
# Default launch: native macOS windows — the MuJoCo viewer app and the Python
# (Tk) remote. No browser, no VNC.
#
# DDS is pinned to lo0 here so simulated rt/lowstate etc. never reach the LAN a
# real Go2 might be on. Containers cannot see that bus, so RViz is not part of
# this mode; use scripts/run-sim.sh + scripts/run-gui.sh if you want RViz.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec "$ROOT/scripts/run-native.sh" "$@"
