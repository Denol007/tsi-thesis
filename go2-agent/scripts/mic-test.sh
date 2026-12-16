#!/usr/bin/env bash
# Record a few seconds from the robot's own microphone, save them here, print the level and
# play the recording on the laptop. Nothing is written on the robot: the sound comes over SSH.
#   scripts/mic-test.sh [seconds]        NOPLAY=1 to skip the playback
# Uses the connection of tools/robot_link.py when it is open, else the key ~/.ssh/go2_robot.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SEC="${1:-6}"
ROBOT="${ROBOT:-root@192.168.88.55}"
CTL="$(ls -d /tmp/go2l-*/c 2>/dev/null | head -1 || true)"
if [ -n "$CTL" ]; then SSH=(ssh -o "ControlPath=$CTL" -o BatchMode=yes)
else SSH=(ssh -i "$HOME/.ssh/go2_robot" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=6); fi
mkdir -p "$ROOT/runs/mic-test"
OUT="$ROOT/runs/mic-test/$(date +%Y%m%d-%H%M%S).wav"
echo "recording $SEC s from the robot's microphone: speak now"
"${SSH[@]}" "$ROBOT" "arecord -q -d $SEC -f S16_LE -r 16000 -c 1 -t wav -" > "$OUT"
"$ROOT/.venv/bin/python" - "$OUT" <<'P'
import sys, wave
import numpy as np
w = wave.open(sys.argv[1]); x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64)
if not len(x):
    sys.exit("empty recording")
db = lambda v: 20 * np.log10(max(v, 1) / 32768)
frames = x[:len(x) // 1600 * 1600].reshape(-1, 1600)                     # 0.1 s frames
rms = np.sqrt((frames ** 2).mean(axis=1))
print(f"{len(x) / w.getframerate():.1f} s | overall {db(np.sqrt((x ** 2).mean())):.0f} dBFS | "
      f"quietest 0.1 s {db(rms.min()):.0f} dBFS | loudest 0.1 s {db(rms.max()):.0f} dBFS | peak {db(abs(x).max()):.0f} dBFS")
print(f"saved {sys.argv[1]}")
P
[ -n "${NOPLAY:-}" ] || afplay "$OUT"
