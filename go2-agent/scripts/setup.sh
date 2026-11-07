#!/usr/bin/env bash
# One-time setup of the agent's Python environment (.venv).
#
# Needs CycloneDDS: on the dev Mac the simulator's native build is reused
# (go2-mujoco-sim/scripts/setup.sh --native builds it); elsewhere point
# CYCLONEDDS_HOME at an install. unitree_sdk2py comes from the simulator's
# vendor checkout, installed without its opencv dependency, which only its
# examples use.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SIM="$ROOT/../go2-mujoco-sim"
export CYCLONEDDS_HOME="${CYCLONEDDS_HOME:-$SIM/native/cyclonedds}"
SDK="${UNITREE_SDK:-$SIM/vendor/unitree_sdk2_python}"
[ -d "$CYCLONEDDS_HOME/lib" ] || { echo "no CycloneDDS at $CYCLONEDDS_HOME (run $SIM/scripts/setup.sh --native)"; exit 1; }
[ -d "$SDK/unitree_sdk2py" ] || { echo "no unitree_sdk2_python at $SDK"; exit 1; }

PY="${PYTHON:-python3.12}"
[ -d "$ROOT/.venv" ] || "$PY" -m venv "$ROOT/.venv"
"$ROOT/.venv/bin/pip" install -q --upgrade pip
"$ROOT/.venv/bin/pip" install -q "cyclonedds==0.10.2" "numpy>=1.24,<2" pillow pyyaml \
    "mcp==2.3.0" "typesafe-sdk==0.7.5" pytest pytest-asyncio \
    "qdrant-client==1.13.3" "torch==2.5.1" "open_clip_torch==2.29.0"   # visual memory (CLIP + Qdrant)
"$ROOT/.venv/bin/pip" install -q --no-deps "$SDK"
"$ROOT/.venv/bin/pip" install -q --no-deps -e "$ROOT"
# The editable install is a convenience only. macOS keeps re-marking files under
# ~/Documents "hidden", and Python 3.12+ skips hidden .pth files, so the scripts
# (run-mcp.sh, test.sh) put the package on PYTHONPATH themselves.
PYTHONPATH="$ROOT" DYLD_LIBRARY_PATH="$CYCLONEDDS_HOME/lib" "$ROOT/.venv/bin/python" -c \
    "import cyclonedds, mcp, unitree_sdk2py, go2agent; print('[go2-agent] env ok')"
