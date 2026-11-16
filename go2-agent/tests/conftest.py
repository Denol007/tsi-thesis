"""A headless go2-mujoco-sim in the apartment, and the real Go2Backend talking to
it over DDS -- the same path the server takes against the robot.

Run through scripts/test.sh (CycloneDDS on lo0, CGL for the camera).
"""
import os, subprocess, sys
from pathlib import Path

import pytest

from go2agent.backend.go2 import Go2Backend
from go2agent.server import build_server
from go2agent.world import World

ROOT = Path(__file__).resolve().parents[1]
# GO2_SIM: a simulator checkout elsewhere (the robot worktree has no built one of its own).
SIM = Path(os.environ.get("GO2_SIM") or ROOT.parent / "go2-mujoco-sim")
WAYPOINTS = SIM / "sim" / "model" / "go2_apartment.waypoints.json"


@pytest.fixture(scope="session")
def backend():
    return Go2Backend(interface="lo0").start()


@pytest.fixture(scope="session")
def world():
    return World.load(WAYPOINTS)


@pytest.fixture(scope="module")
def sim(backend, request):
    """One simulator per test module; tests inside a module share its state.
    A module can set SCENE to run another scene file."""
    scene = getattr(request.module, "SCENE", SIM / "sim" / "model" / "go2_apartment.xml")
    env = dict(os.environ)
    env["GO2_IDL"] = str(SIM / "pkg")
    env["PYTHONPATH"] = f"{SIM / 'sim'}:{SIM / 'pkg'}"
    log = open(ROOT / "tests" / ".sim.log", "w")
    p = subprocess.Popen(
        [str(SIM / "native" / "venv" / "bin" / "python"), str(SIM / "sim" / "go2_sim.py"),
         "--scene", str(scene), "--lidar", "cpu"],
        env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        backend._sm = None                     # forget a previous simulator's last state
        backend.wait_connected(15)
        yield p
    finally:
        p.terminate()
        p.wait(5)
        log.close()


@pytest.fixture
def server(sim, backend, world):
    return build_server(backend, world)
