#!/usr/bin/env bash
# Tests against a headless go2-mujoco-sim (started by the fixtures), over DDS on lo0.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SIM="$ROOT/../go2-mujoco-sim"
export CYCLONEDDS_HOME="$SIM/native/cyclonedds"
export DYLD_LIBRARY_PATH="$CYCLONEDDS_HOME/lib:${DYLD_LIBRARY_PATH:-}"
export CYCLONEDDS_URI="file://$SIM/sim/native/cyclonedds-native.xml"
export MUJOCO_GL="${MUJOCO_GL:-cgl}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"
exec .venv/bin/python -m pytest "$@"
