# Agentic Mission Execution for Quadruped Robots Using MCP and VLMs

Bachelor thesis, Transport and Telecommunication Institute (TSI), Computer Science.
A VLM-driven agent takes a natural-language mission, breaks it into robot skills
and calls them through a Model Context Protocol server on a Unitree Go2 EDU.

| | |
|---|---|
| `go2-mujoco-sim/` | Go2 simulator speaking the robot's own DDS protocol: `SportClient`, front camera via `VideoClient`, LiDAR, and an apartment world with textured objects and waypoints. The agent's L0 backend. See its README. |
| `jev-bench/` | Measurements of Jev (TypeSafe System One): latency vs question count, cost, accuracy on robot commands, Russian vs English. `RESULTS.md`. |
| `jev-integration-map.md` | Where Jev fits in the architecture — 23 integration points and its hard limits. |
| `deck-build/` | Builds the topic-defence slide deck from the supervisor's TSI template. |

Architecture: L0 backend (real robot or simulator behind one interface) →
L1 MCP server → L2 safety layer → L3 agent (ReAct loop).
