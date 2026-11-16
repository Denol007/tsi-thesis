#!/usr/bin/env bash
# ON THE ROBOT: start go2-mcp on 127.0.0.1:8765 (Streamable HTTP, path /mcp). Only reachable
# through an SSH tunnel -- scripts/robot-server.sh on the laptop does all of this.
# The Jev key comes on stdin (one line) and is never written to disk.
#   robot-serve.sh explore   no map for the agent, an empty memory of this run
#   robot-serve.sh map       the outline in config/robot.waypoints.json as the map
set -euo pipefail
G=/root/go2-agent
cd "$G"
MODE="${1:-explore}"
# One server at a time: a previous one survives a dropped SSH session and holds the port.
pkill -f "[g]o2agent.server --config" && sleep 1 || true
IFS= read -r TYPESAFE_API_KEY || true
export TYPESAFE_API_KEY
[ -n "$TYPESAFE_API_KEY" ] || echo "[serve] no Jev key on stdin: perception and screening will be unavailable"
export CYCLONEDDS_HOME="$G/cyclonedds" LD_LIBRARY_PATH="$G/cyclonedds/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$G" PYTHONUNBUFFERED=1
unset CYCLONEDDS_URI
STAMP="$(date +%Y%m%d-%H%M%S)"
RUN="$G/runs/$MODE/$STAMP"
mkdir -p "$RUN/live"
ln -sfn "$RUN/live" "$G/runs/live-current"        # the laptop's live window follows this
"$G/.venv/bin/python" - "$MODE" "$RUN" <<'EOF'
import sys, yaml
from pathlib import Path
mode, run = sys.argv[1], Path(sys.argv[2])
g = Path("/root/go2-agent")
cfg = yaml.safe_load((g / "config" / "robot.yaml").read_text())
cfg.update(interface="eth0",                                   # the robot's own wired net, where DDS is
           waypoints=str(g / "config" / "robot.waypoints.json"),
           journal_dir=str(run), live_dir=str(run / "live"))
cfg["operator"] = {"enabled": True, "port": 8766, "timeout_s": 60}   # the person answers here,
                                                               # through the tunnel, not via the agent
mem = cfg.setdefault("memory", {})
mem["visual"] = {"enabled": True, "remote": "http://127.0.0.1:6334"}   # CLIP + Qdrant on the laptop,
                                                               # through the SSH tunnel
if mode == "explore":
    cfg["explore"] = {"places": str(run / "places.json")}
    mem["path"] = str(run / "memory" / "sightings.jsonl")
else:
    mem["path"] = str(g / "runs" / "memory" / "sightings.jsonl")
(run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
EOF
echo "[serve] $MODE, run dir $RUN"
exec "$G/.venv/bin/python" -m go2agent.server --config "$RUN/config.yaml" --http --host 127.0.0.1 --port 8765
