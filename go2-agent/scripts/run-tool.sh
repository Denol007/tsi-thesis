#!/usr/bin/env bash
# Run a script under tools/ with the same environment as the server and the tests
# (CycloneDDS on lo0, CGL for the simulator's camera).
#   scripts/run-tool.sh tools/demo_video.py all runs/demo
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SIM="$ROOT/../go2-mujoco-sim"
export CYCLONEDDS_HOME="$SIM/native/cyclonedds"
export DYLD_LIBRARY_PATH="$CYCLONEDDS_HOME/lib:${DYLD_LIBRARY_PATH:-}"
export CYCLONEDDS_URI="file://$SIM/sim/native/cyclonedds-native.xml"
export MUJOCO_GL="${MUJOCO_GL:-cgl}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"
exec .venv/bin/python "$@"
