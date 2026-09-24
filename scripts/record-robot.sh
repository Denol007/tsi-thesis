#!/usr/bin/env bash
# Record every DDS topic on a physical Go2 and pull the capture back.
#
#   scripts/record-robot.sh root@192.168.x.x [seconds] [outdir]
#
# Ships the message IDL to the robot's /tmp (tmpfs, gone on reboot) and runs the
# recorder there — the robot's DDS is bound to its own interface with shared
# memory, so it cannot be tapped from another machine. Nothing is installed.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ROBOT="${1:?usage: record-robot.sh user@host [seconds] [outdir]}"
SECS="${2:-45}"
OUT="${3:-captures/$(date +%Y%m%d-%H%M%S)}"
[ -d "$ROOT/pkg/unitree_sdk2py" ] || { echo "run scripts/setup.sh first (builds pkg/)"; exit 1; }
SSHOPTS="-o BatchMode=yes"

echo "shipping IDL + recorder"
ssh $SSHOPTS "$ROBOT" 'rm -rf /tmp/go2rec_pkg && mkdir -p /tmp/go2rec_pkg'
tar --no-xattrs -C "$ROOT/pkg" -czf - unitree_sdk2py 2>/dev/null \
  | ssh $SSHOPTS "$ROBOT" 'tar -xzf - -C /tmp/go2rec_pkg'
scp -q "$ROOT/tools/record.py" "$ROBOT:/tmp/go2rec_pkg/"

echo "recording ${SECS}s"
ssh $SSHOPTS "$ROBOT" "cd /tmp/go2rec_pkg && \
  CYCLONEDDS_URI=file:///unitree/etc/cyclonedds.xml \
  nice -n 5 python3 record.py --secs $SECS --out /root/go2rec" 2>&1 | tail -30

mkdir -p "$OUT"
ssh $SSHOPTS "$ROBOT" 'cd /root && nice -n 5 tar -cf - go2rec | nice -n 5 gzip -1' \
  | tar -xzf - -C "$OUT" --strip-components=1
ssh $SSHOPTS "$ROBOT" 'rm -rf /root/go2rec /tmp/go2rec_pkg'
echo "-> $OUT  ($(du -sh "$OUT" | cut -f1)), robot cleaned"
echo "   replay it with: sim/dds/replay.py --dir $OUT --loop"
