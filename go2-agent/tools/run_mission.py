#!/usr/bin/env python3
"""Run one mission with the L3 agent.

  scripts/run-tool.sh tools/run_mission.py "Find my blue backpack" --sim
  scripts/run-tool.sh tools/run_mission.py "Where is the toy dinosaur?" --model haiku --operator yes

--sim starts a headless simulator in the apartment first and stops it after;
without it the robot (or a simulator you started) must already be up. The
agent reaches the robot only through the go2-mcp server, which it starts
itself over stdio with --config. Claude runs on your Claude Code login.
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT.parent / "go2-mujoco-sim"
sys.path.insert(0, str(ROOT))

from go2agent.l3 import Operator, run_mission  # noqa: E402


def start_sim(scene: Path, log: Path) -> subprocess.Popen:
    env = dict(os.environ, GO2_IDL=str(SIM / "pkg"), PYTHONPATH=f"{SIM / 'sim'}:{SIM / 'pkg'}")
    p = subprocess.Popen([str(SIM / "native" / "venv" / "bin" / "python"), str(SIM / "sim" / "go2_sim.py"),
                          "--scene", str(scene), "--lidar", "cpu"],
                         env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 30:
        if p.poll() is not None:
            raise SystemExit(f"simulator exited: {log.read_text()[-800:]}")
        if "publishing rt/lowstate" in log.read_text():
            time.sleep(2.0)
            return p
        time.sleep(0.3)
    p.terminate()
    raise SystemExit("simulator did not come up in 30 s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("request", help="what the person asks, in plain words")
    ap.add_argument("--model", default="sonnet", help="sonnet | haiku | a full model id")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--operator", default="ask", choices=["ask", "yes", "no"],
                    help="who answers the robot's questions: you on the console, or always yes / no")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "robot.yaml")
    ap.add_argument("--sim", action="store_true", help="start a headless simulator for this mission")
    ap.add_argument("--scene", type=Path, default=SIM / "sim" / "model" / "go2_apartment.xml")
    ap.add_argument("--max-turns", type=int, default=60)
    ap.add_argument("--budget", type=float, default=3.0, help="USD cap for the mission")
    a = ap.parse_args()
    sim = start_sim(a.scene, ROOT / "runs" / "mission-sim.log") if a.sim else None
    try:
        r = asyncio.run(run_mission(a.request, model=a.model, config=a.config, operator=Operator(a.operator),
                                    effort=a.effort, max_turns=a.max_turns, max_budget_usd=a.budget))
    finally:
        if sim:
            sim.terminate()
            sim.wait(5)
    print(json.dumps({k: getattr(r, k) for k in ("outcome", "tool_calls", "tool_errors", "interventions",
                                                  "turns", "duration_s", "cost_usd", "terminal_reason",
                                                  "is_error", "errors", "run_dir")}, indent=1))


if __name__ == "__main__":
    main()
