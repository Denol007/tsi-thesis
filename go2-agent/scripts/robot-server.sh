#!/usr/bin/env bash
# ON THE LAPTOP: run go2-mcp on the robot and tunnel it here, in one SSH session.
# Keep this running; then in another terminal:
#   scripts/run-tool.sh tools/chat.py --server http://127.0.0.1:8765/mcp --explore --model haiku
# Ctrl+C here stops the server on the robot.
#   scripts/robot-server.sh [explore|map]
# Needs: SSH key access to the robot (ROBOT=root@192.168.88.55, KEY=~/.ssh/go2_robot) and
# TYPESAFE_API_KEY in the environment (passed on stdin, never stored on the robot).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ROBOT="${ROBOT:-root@192.168.88.55}"
KEY="${KEY:-$HOME/.ssh/go2_robot}"
MODE="${1:-explore}"
STAMP="$(date +%Y%m%d-%H%M%S)"
SSH=(ssh -i "$KEY" -o IdentitiesOnly=yes -o ServerAliveInterval=10 -o ExitOnForwardFailure=yes)
echo "[robot] syncing the server code"
rsync -az -e "${SSH[*]}" --exclude __pycache__ "$ROOT/go2agent" "$ROOT/config" "$ROOT/scripts" "$ROBOT:/root/go2-agent/"
# The visual memory stays here (CLIP + Qdrant): a fresh collection per explore run.
if [ "$MODE" = explore ]; then COLL="explore_${STAMP//-/_}"; VDIR="$ROOT/runs/visual/explore-$STAMP"
else COLL="go2_robot_frames"; VDIR="$ROOT/runs/visual/robot"; fi
if curl -s -m 2 http://localhost:6333 >/dev/null; then
  "$ROOT/scripts/run-tool.sh" tools/visual_service.py --collection "$COLL" --dir "$VDIR" &
  VPID=$!
  trap 'kill $VPID 2>/dev/null' EXIT
else
  echo "[robot] Qdrant is not running here (docker compose up -d qdrant): no visual memory"
fi
echo "[robot] starting go2-mcp ($MODE) on the robot, tunnels 127.0.0.1:8765 (MCP) and :8766 (operator desk) -> robot, robot:6334 -> here"
printf '%s\n' "${TYPESAFE_API_KEY:-}" | "${SSH[@]}" -L 8765:127.0.0.1:8765 -L 8766:127.0.0.1:8766 -R 6334:127.0.0.1:6334 "$ROBOT" \
  "bash /root/go2-agent/scripts/robot-serve.sh $MODE"
