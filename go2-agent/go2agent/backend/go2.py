"""L0 adapter: the Go2 through Unitree's own SDK.

The same code drives the simulator and the robot -- only the DDS network
interface differs (lo0 for go2-mujoco-sim on this Mac, the robot's ethernet
interface otherwise). Everything here is blocking; the MCP server calls it
from worker threads.

Motion is serialised by a lock: one motor command at a time. stop() takes no
lock, so it always gets through, even while another command is running.
"""
import io
import math
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field

from PIL import Image as PILImage
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.go2.sport.sport_client import SportClient
from unitree_sdk2py.go2.video.video_client import VideoClient
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

# SportModeState.mode, per Unitree's sport-service documentation
MODES = {0: "idle", 1: "balance_stand", 2: "pose", 3: "locomotion", 5: "lying",
         6: "locked_stand", 7: "damping", 8: "recovering", 10: "sitting",
         11: "front_flip", 12: "front_jump", 13: "front_pounce"}
UP = {"balance_stand", "pose", "locomotion", "locked_stand"}
STAND_HEIGHT = 0.25          # body height above which the robot counts as standing
LIE_HEIGHT = 0.15
SETTLE_S = 1.2               # after standing up; the sim ignores Move for 1 s
STALE_S = 1.0                # no sportmodestate for this long -> not connected


class BackendError(RuntimeError):
    pass


@dataclass
class RobotState:
    connected: bool
    mode: str
    standing: bool
    x: float
    y: float
    yaw_deg: float
    body_height: float
    speed: float
    age_s: float             # how old the newest state message is


@dataclass
class Frame:
    id: str
    jpeg: bytes
    width: int
    height: int
    t: float
    x: float
    y: float
    yaw_deg: float


@dataclass
class FrameStore:
    """The last N camera frames, so the agent can look at one again by id."""
    capacity: int = 64
    _frames: "OrderedDict[str, Frame]" = field(default_factory=OrderedDict)

    def add(self, f: Frame) -> None:
        self._frames[f.id] = f
        while len(self._frames) > self.capacity:
            self._frames.popitem(last=False)

    def get(self, fid: str) -> Frame | None:
        return self._frames.get(fid)


class Go2Backend:
    def __init__(self, interface: str = "lo0", domain: int = 0, rpc_timeout: float = 3.0):
        self.interface = interface
        self.domain = domain
        self.rpc_timeout = rpc_timeout
        self.frames = FrameStore()
        self.motion = threading.Lock()
        self._sm = None
        self._sm_t = 0.0
        self._started = False

    # ---------------------------------------------------------------- setup
    def start(self) -> "Go2Backend":
        if self._started:
            return self
        ChannelFactoryInitialize(self.domain, self.interface)
        self._sub = ChannelSubscriber("rt/sportmodestate", SportModeState_)
        self._sub.Init(self._on_state, 10)
        self.sport = SportClient()
        self.sport.SetTimeout(self.rpc_timeout)
        self.sport.Init()
        self.video = VideoClient()
        self.video.SetTimeout(self.rpc_timeout)
        self.video.Init()
        self._started = True
        return self

    def _on_state(self, msg) -> None:
        self._sm, self._sm_t = msg, time.monotonic()

    def wait_connected(self, timeout: float = 10.0) -> RobotState:
        return self._wait(lambda s: s.connected, timeout, "robot state on DDS")

    # ----------------------------------------------------------------- state
    def state(self) -> RobotState:
        m = self._sm
        age = time.monotonic() - self._sm_t if m is not None else math.inf
        if m is None:
            return RobotState(False, "unknown", False, 0, 0, 0, 0, 0, age)
        mode = MODES.get(int(m.mode), f"mode_{m.mode}")
        return RobotState(
            connected=age < STALE_S, mode=mode,
            standing=mode in UP and m.body_height > STAND_HEIGHT,
            x=float(m.position[0]), y=float(m.position[1]),
            yaw_deg=math.degrees(float(m.imu_state.rpy[2])),
            body_height=float(m.body_height),
            speed=math.hypot(float(m.velocity[0]), float(m.velocity[1])),
            age_s=age)

    def _wait(self, pred, timeout: float, what: str) -> RobotState:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            s = self.state()
            if pred(s):
                return s
            time.sleep(0.02)
        raise BackendError(f"timed out after {timeout:.0f} s waiting for {what}; state: {self.state()}")

    def _require_connected(self) -> RobotState:
        s = self.state()
        if not s.connected:
            raise BackendError(f"no robot state for {s.age_s:.1f} s -- robot or DDS link down")
        return s

    def _check(self, code: int, what: str) -> None:
        if code != 0:
            raise BackendError(f"{what} failed with SDK code {code}")

    # ---------------------------------------------------------------- motion
    def stop(self) -> RobotState:
        """StopMove, without the motion lock: it must get through a running command."""
        self._check(self.sport.StopMove(), "StopMove")
        return self.state()

    def stand_up(self) -> RobotState:
        with self.motion:
            s = self._require_connected()
            if s.standing:
                return s
            self._check(self.sport.StandUp(), "StandUp")
            self._wait(lambda s: s.body_height > STAND_HEIGHT, 5.0, "the body to rise")
            self._check(self.sport.BalanceStand(), "BalanceStand")
            time.sleep(SETTLE_S)
            return self._wait(lambda s: s.standing, 3.0, "a balanced stand")

    def lie_down(self) -> RobotState:
        with self.motion:
            self._require_connected()
            self._check(self.sport.StandDown(), "StandDown")
            return self._wait(lambda s: s.mode == "lying" and s.body_height < LIE_HEIGHT,
                              5.0, "lying down")

    # ---------------------------------------------------------------- camera
    def capture(self) -> Frame:
        s = self._require_connected()
        code, data = self.video.GetImageSample()
        self._check(code, "GetImageSample")
        jpeg = bytes(data)
        w, h = PILImage.open(io.BytesIO(jpeg)).size
        f = Frame(uuid.uuid4().hex[:12], jpeg, w, h, time.time(), s.x, s.y, s.yaw_deg)
        self.frames.add(f)
        return f
