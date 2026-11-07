"""The last line of defence: the server process dies in the middle of a move.

Nothing is left to send StopMove. Move just stops arriving, and the robot's
own move timeout has to stop it (1 s in the simulator; on the Go2 still to be
measured). This is the deployment shape: go2-mcp as its own process on stdio.
"""
import os
import signal
import subprocess
import time
from pathlib import Path

import anyio
import yaml
from mcp import Client, StdioServerParameters

ROOT = Path(__file__).resolve().parents[1]


async def test_robot_stops_when_the_server_is_killed(sim, backend, world, tmp_path):
    backend.stand_up()
    cfg = yaml.safe_load((ROOT / "config" / "sim.yaml").read_text())
    cfg["waypoints"] = str((ROOT / "config" / cfg["waypoints"]).resolve())
    cfg["journal_dir"] = str(tmp_path)
    cfg["screening"] = {"judge": "off"}                 # this tests the watchdog, not the Jev check
    cfg["memory"] = {"path": str(tmp_path / "sightings.jsonl"), "judge": "words", "visual": {"enabled": False}}
    config = tmp_path / "watchdog.yaml"                 # unique path: finds the process below
    config.write_text(yaml.safe_dump(cfg))
    params = StdioServerParameters(command=str(ROOT / "scripts" / "run-mcp.sh"),
                                   args=["--config", str(config)], env=dict(os.environ))
    x0 = backend.state().x
    walking = killed_at = None
    with anyio.move_on_after(10):
        async with Client(params) as c:
            async with anyio.create_task_group() as tg:
                async def mover():
                    try:
                        await c.call_tool("move", {"direction": "forward", "distance": "medium"})
                    except Exception:
                        pass                            # the server is gone mid-call

                tg.start_soon(mover)
                await anyio.sleep(1.0)
                walking = backend.state().speed
                pid = int(subprocess.run(["pgrep", "-f", str(config)], capture_output=True,
                                         text=True).stdout.split()[0])
                os.kill(pid, signal.SIGKILL)
                killed_at = time.monotonic()
                while backend.state().speed > 0.05 and time.monotonic() - killed_at < 3:
                    await anyio.sleep(0.02)
                stopped_s = time.monotonic() - killed_at
                tg.cancel_scope.cancel()
    assert killed_at is not None, "the move never started"
    assert walking > 0.2, f"not walking before the kill (speed {walking:.2f})"
    assert stopped_s < 1.5, f"still walking {stopped_s:.2f} s after the server died"
    assert backend.state().x - x0 < 2.0                 # did not finish the 2.5 m on its own
    assert backend.state().standing                     # stopped into a stand, did not fall
