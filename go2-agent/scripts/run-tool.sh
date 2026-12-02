#!/usr/bin/env bash
# Run a script under tools/ with the same environment as the server and the tests
# (CycloneDDS on lo0, CGL for the simulator's camera).
#   scripts/run-tool.sh tools/demo_video.py all runs/demo
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SIM="$ROOT/../go2-mujoco-sim"
export CYCLONEDDS_HOME="$SIM/native/cyclonedds"
export DYLD_LIBRARY_PATH="$CYCLONEDDS_HOME/lib:${DYLD_LIBRARY_PATH:-}"
# The robot copy: DDS goes out on the interface in config/robot.yaml (the SDK builds
# its own CycloneDDS config for it), never the simulator's loopback-only file.
# Robot copy: the SDK binds DDS to the config's interface. For the simulator set
# GO2_DDS_URI to the loopback CycloneDDS config (tools/run_eval.py does).
if [ -n "${GO2_DDS_URI:-}" ]; then export CYCLONEDDS_URI="$GO2_DDS_URI"; else unset CYCLONEDDS_URI; fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"
exec .venv/bin/python "$@"
