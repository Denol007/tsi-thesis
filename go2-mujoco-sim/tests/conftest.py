"""End-to-end fixtures: a headless simulator in a subprocess, driven over DDS by
Unitree's own SDK clients -- exactly what L1 will do against the real robot.

Run through scripts/test.sh, which sets up CycloneDDS on lo0 the same way
scripts/run-native.sh does.

Two different `unitree_sdk2py` packages are involved and must not meet: the sim
imports the IDL-only copy in pkg/ (with the grafted ROS types), the tests import
the full SDK from vendor/ for its clients.
"""
import os, subprocess, sys, time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor" / "unitree_sdk2_python"))

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
from unitree_sdk2py.go2.sport.sport_client import SportClient
from unitree_sdk2py.go2.video.video_client import VideoClient

MOVE_TIMEOUT = 1.0
ChannelFactoryInitialize(0, os.environ.get("GO2_TEST_IF", "lo0"))


class State:
    """Latest rt/sportmodestate, plus helpers to wait on it."""

    def __init__(self):
        self.msg = None
        self.listeners = []             # fn(msg) on every message, for tests that time the stream
        self.sub = ChannelSubscriber("rt/sportmodestate", SportModeState_)
        self.sub.Init(self._on, 10)

    def _on(self, m):
        self.msg = m
        for fn in list(self.listeners):
            fn(m)

    def wait(self, pred, timeout, what="condition"):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.msg is not None and pred(self.msg):
                return self.msg
            time.sleep(0.02)
        raise AssertionError(f"timed out after {timeout}s waiting for {what}; last: "
                             f"{describe(self.msg)}")


def describe(m):
    if m is None:
        return "no sportmodestate"
    return (f"mode={m.mode} progress={m.progress:.2f} pos=({m.position[0]:+.2f}, "
            f"{m.position[1]:+.2f}) h={m.body_height:.3f} v=({m.velocity[0]:+.2f}, "
            f"{m.velocity[1]:+.2f})")


_state = None


@pytest.fixture(scope="session")
def state():
    global _state
    if _state is None:
        _state = State()
    return _state


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "sim(scene='go2_scene.xml', lidar=False): how to start the simulator")


@pytest.fixture
def sim(state, request):
    """A fresh simulator per test, so one test's pose never leaks into the next.

    Defaults to the open arena without LiDAR (fast); a test asks for more with
    @pytest.mark.sim(scene="go2_apartment.xml", lidar=True).
    """
    mark = request.node.get_closest_marker("sim")
    opts = {"scene": "go2_scene.xml", "lidar": False, **(mark.kwargs if mark else {})}
    env = dict(os.environ)
    env["GO2_IDL"] = str(ROOT / "pkg")
    env["PYTHONPATH"] = f"{ROOT / 'sim'}:{ROOT / 'pkg'}"
    log = open(ROOT / "tests" / ".sim.log", "w")
    p = subprocess.Popen(
        [sys.executable, str(ROOT / "sim" / "go2_sim.py"),
         "--scene", str(ROOT / "sim" / "model" / opts["scene"]),
         "--lidar", "cpu" if opts["lidar"] else "none",
         "--move-timeout", str(MOVE_TIMEOUT)],
        env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        state.msg = None
        # a fresh sim starts in damp, lying on the floor
        state.wait(lambda m: m.mode == 7, 15, "the new simulator to publish")
        yield p
    finally:
        p.terminate()
        p.wait(5)
        log.close()


@pytest.fixture
def sport(sim):
    c = SportClient()
    c.SetTimeout(3.0)
    c.Init()
    return c


@pytest.fixture
def video(sim):
    c = VideoClient()
    c.SetTimeout(3.0)
    c.Init()
    return c
