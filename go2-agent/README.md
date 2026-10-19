# go2-agent

L1 of the thesis architecture: the Unitree Go2 as a **Model Context Protocol server**.
Any MCP client — a cloud LLM, a local one, or a Jev router — drives the robot through the
same tools. Plan and design: [`../docs/plan-l1-mcp.md`](../docs/plan-l1-mcp.md).

Status: **steps 1–2** — the skeleton, plus `move`/`turn` behind the deterministic L2 gate,
the motion watchdog and the audit journal. Navigation (`go_to`) and perception through Jev
are next.

```
MCP client ─► go2agent.server ─► L2 SafetyGate ─► Go2Backend ─► SportClient / VideoClient /
              (MCPServer 2.3)    (rules in code)   (watchdog)    rt/sportmodestate / rt/utlidar/cloud
                    │                                               │ DDS
                    └─► Journal (JSONL, runs/)   go2-mujoco-sim  ◄──┴──►  real Go2 EDU
```

## Run

```bash
scripts/setup.sh                                  # .venv: cyclonedds, unitree_sdk2py, mcp, typesafe-sdk
../go2-mujoco-sim/scripts/run-native.sh sim       # the simulator (apartment)
scripts/run-mcp.sh                                # MCP over stdio, config/sim.yaml
scripts/run-mcp.sh --http --port 8765             # or Streamable HTTP
scripts/test.sh                                   # tests: starts its own headless simulator
```

On the robot: `scripts/run-mcp.sh --config config/robot.yaml` with the interface wired to it
and a waypoints file recorded on site.

## Tools so far

| tool | does | annotations |
|---|---|---|
| `get_status` | pose, room, standing, mode, speed | read-only |
| `list_places` | named places from the waypoints file | read-only |
| `check_path` | LiDAR free space in a direction, and which distance bands would pass L2 | read-only |
| `stand_up` / `lie_down` | `StandUp` → `BalanceStand` → settle / `StandDown` | moves the robot |
| `move` | `direction` forward/back/left/right × `distance` step/short/medium = 0.3/1.0/2.5 m | moves the robot |
| `turn` | `direction` left/right × `angle` slight/quarter/half = 20/90/180° | moves the robot |
| `stop` | `StopMove`; never gated, bypasses the motion lock, ends a running move/turn | stops the robot |
| `capture` | front-camera JPEG + `frame_id`, pose, room | read-only |

Resources: `robot://map` (places and rooms — never object positions), `robot://status`,
`robot://frames/{frame_id}` (last 64 frames), `robot://audit/recent` (last 50 calls).

No tool takes a free number; tests enforce it. `move`/`turn` results: `done`, `blocked`
(obstacle in the loop), `timeout`, `stopped`, `cancelled`, `error`, or `rejected` (L2 said no,
nothing was sent; `detail` says which rule and what to try instead).

## L2: deterministic rules (`go2agent/safety/gate.py`)

Checked before any motor command; a failure blocks the call with no model involved. All
rules run so the journal has the whole picture; the reason returned is the first failure.

| rule | move | turn | stand/lie |
|---|---|---|---|
| `connected` — robot state is live | ✓ | ✓ | ✓ |
| `standing` | ✓ | ✓ | |
| `one_at_a_time` — no other motion running | ✓ | ✓ | ✓ |
| `geofence` — the straight path, with a 0.2 m footprint, stays inside the map's rooms and out of `no_go` zones | ✓ | | |
| `lidar_fresh` — a cloud younger than 0.5 s | ✓ | ✓ | |
| `path_clear` — free space ≥ distance + 0.35 m from the body edge | ✓ | | |
| `turn_clear` — nothing within 0.42 m of the body centre | | ✓ | |
| `rate_limit` — ≤ 30 motor commands per 60 s (spent only when the rest pass) | ✓ | ✓ | ✓ |

The LiDAR cloud is levelled with the IMU's roll and pitch and cut to 0.05–0.55 m above the
floor: a degree of pitch otherwise lifts the floor 5 cm at 3 m and it reads as a wall, while
a table top higher than the robot is not an obstacle.

## Watchdog (`Go2Backend.move` / `turn`)

- Closed loop on odometry (move: heading and line held) or IMU yaw (turn); `Move` at 10 Hz.
- In the loop: obstacle closer than 0.25 m from the body edge → `blocked`; segment timeout
  (2 × expected time) → `timeout`; `stop` → `stopped`; MCP request cancelled → `cancelled`.
  Every ending sends `StopMove`.
- If the server process itself dies, `Move` stops arriving and the robot's own move timeout
  stops it (1 s in the simulator; on the Go2 still to be measured). Tested by killing the
  server mid-move.

## Journal (`go2agent/safety/journal.py`)

One JSON line per tool call in `runs/go2-mcp-<start time>.jsonl`: `seq`, `ts`, `tool`, `args`,
`pose_before`/`pose_after`, `decision` and every rule `checks`, `result`, `outcome`
(ok / rejected / error / cancelled), `latency_ms`. Raw material for the mission grader and
the failure analysis. The client's model id and Jev probabilities join it in later steps.

## Notes

- SDK calls block; the server runs them in worker threads. One motor command at a time
  (lock); `stop` skips the lock so it always gets through. The MCP SDK handles requests
  concurrently, so `stop` arrives while a `move` is still running.
- Not measured on the real robot yet: its move timeout, the `SportModeState` mode codes, and
  which frame `rt/utlidar/cloud` comes in (the backend handles the sensor frame with
  `lidar_mount` and `odom`). Odometry in the simulator is perfect; on the robot it drifts.
- macOS keeps re-marking files under `~/Documents` hidden, and Python 3.12+ ignores hidden
  `.pth` files, which silently breaks the editable install for subprocesses. The scripts
  set `PYTHONPATH` instead of relying on it.
