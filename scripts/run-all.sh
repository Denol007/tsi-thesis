#!/usr/bin/env bash
# Everything: simulator, web remote, RViz + Tk remote in native VNC windows.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
"$ROOT/scripts/run-sim.sh"
sleep 8
"$ROOT/scripts/run-gui.sh"
