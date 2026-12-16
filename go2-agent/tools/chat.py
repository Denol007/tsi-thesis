#!/usr/bin/env python3
"""Talk to the robot: a live conversation with the L3 agent.

  scripts/run-tool.sh tools/chat.py                  # opens the simulator window too
  scripts/run-tool.sh tools/chat.py --model haiku
  scripts/run-tool.sh tools/chat.py --sim            # the simulator instead of the robot

This is the robot copy: by default it talks to the Go2 on the cable (config/robot.yaml)
and starts no simulator.

--explore starts the robot from nothing: no map, no place names, an empty memory
(its own sightings, photos and Qdrant collection under runs/explore/<id>). You
tell it where it is ("this is the kitchen") and it remembers; go_to then walks
back there along the way it came.

A second window shows what the robot sees: every photo it takes, with Jev's
boxes (green = sure, yellow = worth a closer look); --no-live leaves it closed.

Type a task ("find my blue backpack"), a question ("where did you see the dog
bowl?") or a direct command ("stand up", "go to the kitchen", "turn left").
The agent answers in your language. When the robot needs a person -- the
safety check asks for a yes, or the agent asks you something -- the question
appears here and you answer it. Ctrl+C stops what the agent is doing (a
motion in progress stops too); Ctrl+C again at the prompt, or /quit, ends.
Everything is logged in runs/chats/<id>/events.jsonl.
"""
import argparse
import asyncio
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT.parent / "go2-mujoco-sim"
sys.path.insert(0, str(ROOT))

from go2agent.l3.agent import MODELS, AgentSession, Operator  # noqa: E402
from go2agent.live import clear  # noqa: E402

LIVE = ROOT / "runs" / "live"            # live_dir in config/sim.yaml and robot.yaml

DIM, BOLD, CYAN, YELLOW, RESET = "\033[2m", "\033[1m", "\033[36m", "\033[33m", "\033[0m"


def start_viewer(log: Path) -> subprocess.Popen:
    """The simulator with its MuJoCo window (mjpython), in the apartment."""
    p = subprocess.Popen([str(SIM / "scripts" / "run-native.sh"), "sim"], stdout=open(log, "w"),
                         stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 40:
        if p.poll() is not None:
            raise SystemExit(f"simulator exited:\n{log.read_text()[-800:]}")
        if "lowstate=" in log.read_text():          # its first status line: physics and DDS are up
            time.sleep(2.0)
            return p
        time.sleep(0.3)
    os.killpg(p.pid, signal.SIGTERM)
    raise SystemExit("the simulator did not come up in 40 s")


def follow_robot(target: str, key: Path) -> None:
    """With the server on the robot its pictures are drawn there: copy them here, twice a
    second, for the live window."""
    import threading

    def loop():
        while True:
            subprocess.run(["rsync", "-az", "--delete", "-e",
                            # tools/robot_link.py passes its shared connection, opened by password
                            os.environ.get("GO2_SSH_CMD")
                            or f"ssh -i {key} -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=5",
                            f"{target}:/root/go2-agent/runs/live-current/", f"{LIVE}/"],
                           capture_output=True)
            time.sleep(0.5)
    threading.Thread(target=loop, name="live-sync", daemon=True).start()


def start_live() -> subprocess.Popen:
    """The window with the robot's eyes: each photo, with Jev's boxes (tools/live_view.py)."""
    (ROOT / "runs").mkdir(exist_ok=True)
    clear(LIVE)
    return subprocess.Popen([sys.executable, str(ROOT / "tools" / "live_view.py"), "--dir", str(LIVE)],
                            stdout=subprocess.DEVNULL, stderr=open(ROOT / "runs" / "live-view.log", "w"),
                            start_new_session=True)


def explore_config(base_config: Path) -> Path:
    """A copy of the config for a robot that knows nothing: the explore section, and
    memory, photos and a Qdrant collection of its own. Paths made absolute."""
    cfg = yaml.safe_load(base_config.read_text())
    base = base_config.resolve().parent
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    d = ROOT / "runs" / "explore" / stamp
    d.mkdir(parents=True)
    cfg["waypoints"] = str((base / cfg["waypoints"]).resolve())      # for the safety layer only
    cfg["journal_dir"] = str(d)
    cfg["live_dir"] = str(LIVE)
    cfg["explore"] = {"places": str(d / "places.json")}
    mem = cfg.setdefault("memory", {})
    mem["path"] = str(d / "memory" / "sightings.jsonl")
    vis = mem.setdefault("visual", {})
    vis.update(dir=str(d / "memory" / "frames"), collection=f"explore_{stamp.replace('-', '_')}")
    out = d / "config.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def show(line: str) -> None:
    if line.lstrip().startswith("[agent]"):
        print(f"{CYAN}{line.replace('[agent] ', '')}{RESET}", flush=True)
    elif line.lstrip().startswith("[operator]"):
        print(f"{YELLOW}{line}{RESET}", flush=True)
    else:
        print(f"{DIM}{line}{RESET}", flush=True)


async def chat(a) -> None:
    session = AgentSession(a.model, a.config, Operator("ask"), a.effort, a.max_turns, a.budget,
                           chat=True, echo=show, explore=a.explore, server_url=a.server,
                           operator_url=a.operator_url)
    loop = asyncio.get_running_loop()
    async with session:
        if a.explore:
            print(f"{BOLD}Explore mode:{RESET} no map, no place names, empty memory ({a.config.parent}).")
        print(f"{BOLD}Go2 agent ({MODELS.get(a.model, a.model)}, effort {a.effort}).{RESET} "
              f"Type a task or a command; Ctrl+C stops the agent; /quit ends.\n"
              f"{DIM}log: {session.run_dir}{RESET}")
        while True:
            try:
                text = (await asyncio.to_thread(input, f"\n{BOLD}you>{RESET} ")).strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text:
                continue
            if text in ("/quit", "/exit"):
                break
            turn = asyncio.ensure_future(session.ask(text))
            loop.add_signal_handler(signal.SIGINT, lambda: asyncio.ensure_future(session.interrupt()))
            try:
                r = await turn
                cost = f", ~${r.cost_usd:.3f} at API prices" if r.cost_usd is not None else ""
                print(f"{DIM}[{r.tool_calls} tool calls, {r.duration_s or 0:.0f} s{cost}"
                      f"{', interrupted' if (r.terminal_reason or '').startswith('aborted') else ''}]{RESET}")
            except Exception as e:
                print(f"{YELLOW}agent error: {type(e).__name__}: {e}{RESET}")
            finally:
                loop.remove_signal_handler(signal.SIGINT)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="sonnet", help="sonnet | haiku | a full model id")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "robot.yaml")
    ap.add_argument("--sim", action="store_true", help="start the simulator window (with --config config/sim.yaml)")
    ap.add_argument("--no-live", action="store_true", help="do not open the window with the robot's eyes")
    ap.add_argument("--explore", action="store_true", help="no map, no place names, an empty memory")
    ap.add_argument("--robot", default="root@192.168.88.55", help="with --server: where the live pictures come from")
    ap.add_argument("--robot-key", type=Path, default=Path.home() / ".ssh" / "go2_robot")
    ap.add_argument("--operator-url", default="http://127.0.0.1:8766",
                    help="the server's operator desk, where your yes/no goes (not through the agent)")
    ap.add_argument("--server", help="a go2-mcp running on the robot, e.g. http://127.0.0.1:8765/mcp "
                    "(through scripts/robot-server.sh); its own config then decides map or explore")
    ap.add_argument("--max-turns", type=int, default=60)
    ap.add_argument("--budget", type=float, default=3.0, help="USD cap per request")
    a = ap.parse_args()
    if a.explore and not a.server:
        a.config = explore_config(a.config)
    sim = start_viewer(ROOT / "runs" / "chat-sim.log") if a.sim else None
    live = None if a.no_live else start_live()
    if live and a.server:
        follow_robot(a.robot, a.robot_key)
    try:
        asyncio.run(chat(a))
    finally:
        for p in (live, sim):
            if p:
                os.killpg(p.pid, signal.SIGTERM)
        print("bye")


if __name__ == "__main__":
    main()
