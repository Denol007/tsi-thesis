#!/usr/bin/env bash
# Start the Go2 MCP server. Defaults to the simulator config and stdio.
#   scripts/run-mcp.sh                                   # stdio, config/sim.yaml
#   scripts/run-mcp.sh --config config/robot.yaml --http # Streamable HTTP on :8765
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SIM="$ROOT/../go2-mujoco-sim"
export CYCLONEDDS_HOME="${CYCLONEDDS_HOME:-$SIM/native/cyclonedds}"
export DYLD_LIBRARY_PATH="$CYCLONEDDS_HOME/lib:${DYLD_LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CYCLONEDDS_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
unset CYCLONEDDS_URI          # robot copy: the SDK binds DDS to the config's interface
exec "$ROOT/.venv/bin/python" -m go2agent.server "$@"
