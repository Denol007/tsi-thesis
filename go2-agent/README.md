# go2-agent

L1 of the thesis architecture: the Unitree Go2 as a **Model Context Protocol server**.
Any MCP client — a cloud LLM, a local one, or a Jev router — drives the robot through the
same tools. Plan and design: [`../docs/plan-l1-mcp.md`](../docs/plan-l1-mcp.md).

Status: **step 1 (skeleton)**. Motion with distances, navigation, perception through Jev
and the L2 safety gate are next.

```
MCP client ─► go2agent.server (MCPServer, mcp 2.3) ─► Go2Backend ─► SportClient / VideoClient / rt/sportmodestate
                                                                        │ DDS
                                                     go2-mujoco-sim  ◄──┴──►  real Go2 EDU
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
| `stand_up` / `lie_down` | `StandUp` → `BalanceStand` → settle / `StandDown` | moves the robot |
| `stop` | `StopMove`, bypasses the motion lock | stops the robot |
| `capture` | front-camera JPEG + `frame_id`, pose, room | read-only |

Resources: `robot://map` (places and rooms — never object positions), `robot://status`,
`robot://frames/{frame_id}` (last 64 frames).

No tool takes a free number; tests enforce it.

## Notes

- SDK calls block; the server runs them in worker threads. One motor command at a time
  (lock); `stop` skips the lock so it always gets through.
- macOS keeps re-marking files under `~/Documents` hidden, and Python 3.12+ ignores hidden
  `.pth` files, which silently breaks the editable install for subprocesses. The scripts
  set `PYTHONPATH` instead of relying on it.
