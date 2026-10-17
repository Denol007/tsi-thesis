#!/usr/bin/env bash
# End-to-end tests: headless simulator + Unitree's own SDK clients over DDS on lo0.
#   scripts/test.sh            all tests
#   scripts/test.sh -k move    pytest args pass through
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
N="$ROOT/native"
[ -x "$N/venv/bin/python" ] || { echo "run scripts/setup.sh --native first"; exit 1; }
export CYCLONEDDS_HOME="$N/cyclonedds"
export DYLD_LIBRARY_PATH="$N/cyclonedds/lib:${DYLD_LIBRARY_PATH:-}"
export CYCLONEDDS_URI="file://$ROOT/sim/native/cyclonedds-native.xml"
# CGL: an offscreen GL context that works on any thread, no window needed
export MUJOCO_GL="${MUJOCO_GL:-cgl}"
cd "$ROOT"
exec "$N/venv/bin/python" -m pytest "$@"
