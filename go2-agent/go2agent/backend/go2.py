"""L0 adapter: the Go2 through Unitree's own SDK.

The same code drives the simulator and the robot -- only the DDS network
interface differs (lo0 for go2-mujoco-sim on this Mac, the robot's ethernet
interface otherwise). Everything here is blocking; the MCP server calls it
from worker threads.

Motion is serialised by a lock: one motor command at a time. stop() takes no
lock, so it always gets through, even while another command is running, and
it ends any running move or turn.

move() and turn() are the watchdog: they hold Move at 10 Hz in a closed loop
on odometry/IMU, stop on an obstacle in the LiDAR cloud, on their own
timeout, on stop(), or when the caller cancels; whichever way they end,
StopMove is sent. If this process dies instead, Move stops arriving and the
robot's own move timeout stops it (1 s in the simulator).
"""
import io
import math
import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field

import numpy as np
from PIL import Image as PILImage
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.go2.sport.sport_client import SportClient
from unitree_sdk2py.go2.video.video_client import VideoClient
from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

from .. import geometry as geo

# SportModeState.mode, per Unitree's sport-service documentation
MODES = {0: "idle", 1: "balance_stand", 2: "pose", 3: "locomotion", 5: "lying",
         6: "locked_stand", 7: "damping", 8: "recovering", 10: "sitting",
         11: "front_flip", 12: "front_jump", 13: "front_pounce"}
# "idle" is up too: the real Go2 (firmware with mcf_main) reports mode 0 both lying
# (body 0.08 m) and standing after StandUp/BalanceStand (0.32 m); the height tells them apart.
UP = {"idle", "balance_stand", "pose", "locomotion", "locked_stand"}
STAND_HEIGHT = 0.25          # body height above which the robot counts as standing
LIE_HEIGHT = 0.15
SETTLE_S = 2.0               # after standing up; the sim ignores Move for 1 s, and on the real
                             # Go2 the first motion after stand_up did nothing 3 times of 3
                             # (a quarter turn: 0.1 deg in 8.9 s) with 1.2 s
WAKE_S = 1.5                 # a motion with no progress at all for this long: BalanceStand again
STALE_S = 1.0                # no sportmodestate for this long -> not connected
LIDAR_STALE_S = 0.5          # no cloud for this long -> no motion
OBSTACLE_BAND = (0.05, 0.55) # height above the floor of what the body can hit (a
                             # table top higher up is not an obstacle)
SELF_RADIUS = 0.15           # returns this close to the base are the robot itself
MEM_HITS = 3                 # a cell counts once it was seen this often (a passer-by's legs are not)
MEM_NEAR = 0.45              # m: nearer than this at the time, it is the live cloud's business
                             # (and may be the robot's own legs)
REMEMBER_S = 180.0           # obstacles that left the LiDAR's view are kept this long (odom clouds)
REMEMBER_R = 3.0             # ... and used within this distance of the robot
MEM_CELL = 0.05
CLOUD_WINDOW = 0.6           # s of odom-frame clouds merged: one real L1 message covers only
                             # part of the field of view (a step read "free" and then 0.53 m)

TICK = 0.1                   # Move period, 10 Hz
SPEED = {"forward": 0.5, "back": 0.3, "left": 0.25, "right": 0.25}   # m/s cruise
MIN_SPEED = 0.15             # the real Go2 barely moves below ~0.1 m/s (measured 2026-11-12)
TURN_RATE = (0.5, 1.0)       # rad/s, min and max: the real Go2 barely turns below ~0.3 rad/s
                             # (2026-11-12: 20 deg turns stalled at 10 deg with a 0.25 floor)
STALL_S = 0.8                # no progress for this long: raise the command (real robot deadband)
CLOSE_ENOUGH = 0.85          # share of a move/turn that counts as done when time runs out
MAX_FRAME = (1280, 720)       # frames larger than this are scaled down (the real camera: 1920x1080)
POS_TOL = 0.04               # m, a move is done this close to its target
YAW_TOL = math.radians(2.5)
STOP_MARGIN = 0.25           # m from the body edge: closer than this, stop
HOLD_S = 1.0                 # stale LiDAR: hold still this long waiting for a cloud, then give up
DOWN_GRACE_S = 0.3           # "not standing" / state gap must last this long to end a motion


class BackendError(RuntimeError):
    pass


class Busy(BackendError):
    """Another motion command holds the robot."""


@dataclass
class Motion:
    """How a move or turn ended."""
    status: str              # done | blocked | timeout | stopped | cancelled | error
    detail: str
    moved_m: float = 0.0
    turned_deg: float = 0.0
    duration_s: float = 0.0
    clearance_m: float | None = None   # at the end, in the direction of motion
    diag: dict = field(default_factory=dict)   # data ages, body height, holds: for the journal


def describe(s: "RobotState") -> str:
    return f"mode {s.mode}, body {s.body_height:.2f} m, state {s.age_s:.2f} s old"


class _Watch:
    """Grace periods and diagnostics for one move or turn.

    A single late message must not end a motion, but it must not be acted on
    either: while data is stale or the robot looks down, the loop holds still
    (Move 0) and only gives up once the condition has lasted DOWN_GRACE_S (state)
    or HOLD_S (LiDAR)."""

    def __init__(self):
        self.cloud_age_max = self.state_age_max = 0.0
        self.body_min = math.inf
        self.holds = 0
        self._down = self._blind = None

    def see(self, s: "RobotState", cloud_age: float | None = None) -> None:
        self.state_age_max = max(self.state_age_max, min(s.age_s, 99.0))
        self.body_min = min(self.body_min, s.body_height)
        if cloud_age is not None:
            self.cloud_age_max = max(self.cloud_age_max, min(cloud_age, 99.0))

    @staticmethod
    def _since(flag: bool, t0: float | None, now: float) -> tuple[float | None, float]:
        if not flag:
            return None, 0.0
        t0 = t0 or now
        return t0, now - t0

    def down_for(self, s: "RobotState", now: float) -> float:
        self._down, d = self._since(not (s.connected and s.standing), self._down, now)
        return d

    def blind_for(self, stale: bool, now: float) -> float:
        self._blind, d = self._since(stale, self._blind, now)
        return d

    def to_json(self) -> dict:
        return {"cloud_age_max_s": round(self.cloud_age_max, 3),
                "state_age_max_s": round(self.state_age_max, 3),
                "body_min_m": round(self.body_min, 3) if self.body_min < math.inf else None,
                "holds": self.holds}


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
    body_height: float = 0.32     # the camera's height above the floor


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
    def __init__(self, interface: str = "lo0", domain: int = 0, rpc_timeout: float = 3.0,
                 lidar_mount: tuple = (0.19, 0.0, 0.06), lidar_topic: str = "rt/utlidar/cloud",
                 rear_blind: bool = False):
        """lidar_topic: the sim's rt/utlidar/cloud is in a level sensor frame; on the real
        Go2 that topic is in the tilted sensor frame, and rt/utlidar/cloud_deskewed (odom,
        padded with (0, 0, 0) points) is the one to use."""
        self.interface = interface
        # The real Go2's L1 sits under the head and sees nothing behind the body: "no points
        # behind" is then "not seen", not "free" (2026-11-16: the robot walked 2.5 m backwards
        # into a table it had seen 0.16 m ahead before turning round). With rear_blind the
        # backend remembers what it saw (odom clouds) and gives it back once it is behind.
        self.rear_blind = rear_blind
        self._mem: dict[tuple[int, int], list] = {}   # cell -> [x, y, height, last seen, hits]
        self._mem_lock = threading.Lock()
        self.lidar_topic = lidar_topic
        self.domain = domain
        self.rpc_timeout = rpc_timeout
        self.lidar_mount = np.asarray(lidar_mount, dtype=np.float32)   # sensor in the base frame
        self.frames = FrameStore()
        self.motion = threading.Lock()
        self.move_calls = 0                # Move commands sent, ever; tests check L2 sent none
        self._abort = threading.Event()    # set by stop(): ends the running move/turn
        self.stops = 0                     # stop() calls, ever: a go_to ends if this changes
        self._sm = None
        self._sm_t = 0.0
        self._cloud = None
        self._cloud_t = 0.0
        self._odom_clouds: deque = deque()   # (t, xyz in odom) of the last CLOUD_WINDOW s
        self.cloud_listeners = []          # fn(points xyz body frame, x, y, yaw_deg) per cloud
        self._started = False

    # ---------------------------------------------------------------- setup
    def start(self) -> "Go2Backend":
        if self._started:
            return self
        ChannelFactoryInitialize(self.domain, self.interface)
        self._sub = ChannelSubscriber("rt/sportmodestate", SportModeState_)
        self._sub.Init(self._on_state, 10)
        self._lidar_sub = ChannelSubscriber(self.lidar_topic, PointCloud2_)
        self._lidar_sub.Init(self._on_cloud, 2)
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

    def _on_cloud(self, msg) -> None:
        now = time.monotonic()
        if msg.header.frame_id == "odom":            # keep a short window: points stay put in odom
            p = self._xyz(msg)
            self._odom_clouds.append((now, p))
            while self._odom_clouds and now - self._odom_clouds[0][0] > CLOUD_WINDOW:
                self._odom_clouds.popleft()
            if self.rear_blind and self._sm is not None:
                self._remember(p, now)
        self._cloud, self._cloud_t = msg, now
        if self.cloud_listeners and self._sm is not None:
            try:
                pts, _ = self.obstacles(with_height=True)
                s = self.state()
                for fn in self.cloud_listeners:
                    fn(pts, s.x, s.y, s.yaw_deg)
            except Exception as e:                 # never kill the DDS thread
                print(f"[go2] cloud listener failed: {e!r}", flush=True)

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

    # ----------------------------------------------------------------- lidar
    def obstacles(self, with_height: bool = False) -> tuple[np.ndarray, float]:
        """LiDAR returns the body could hit, as body-frame XY (XY plus height above
        the floor with `with_height`), and the cloud's age.

        The simulator publishes the cloud in the sensor frame ("utlidar_lidar")
        at lidar_mount; a cloud in "odom" is moved into the body frame with the
        current pose. Which one the real L1 sends is still to be checked on the
        robot.
        """
        m, t = self._cloud, self._cloud_t
        if m is None:
            return np.zeros((0, 3 if with_height else 2), dtype=np.float32), math.inf
        s = self.state()
        if m.header.frame_id == "odom":
            window = list(self._odom_clouds)
            p = np.concatenate([q for _, q in window]) if window else self._xyz(m)
            c, sn = math.cos(math.radians(s.yaw_deg)), math.sin(math.radians(s.yaw_deg))
            dx, dy = p[:, 0] - s.x, p[:, 1] - s.y
            xy = np.stack([c * dx + sn * dy, -sn * dx + c * dy], axis=1)
            z_floor = p[:, 2] - (self._sm.position[2] - s.body_height)
            if self.rear_blind:
                old = self._behind(s)
                if len(old):
                    xy = np.concatenate([xy, old[:, :2]])
                    z_floor = np.concatenate([z_floor, old[:, 2]])
        else:
            p = self._xyz(m)
            # Sensor -> base, then level it with the IMU's roll and pitch: a pitch of
            # one degree lifts the floor 5 cm at 3 m, enough to read as a wall.
            b = p + self.lidar_mount
            roll, pitch = float(self._sm.imu_state.rpy[0]), float(self._sm.imu_state.rpy[1])
            cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
            R = np.array([[cp, sp * sr, sp * cr],          # Ry(pitch) @ Rx(roll)
                          [0.0, cr, -sr],
                          [-sp, cp * sr, cp * cr]], dtype=np.float32)
            lv = b @ R.T
            xy = lv[:, :2]
            z_floor = lv[:, 2] + s.body_height
        keep = ((z_floor > OBSTACLE_BAND[0]) & (z_floor < OBSTACLE_BAND[1])
                & (np.hypot(xy[:, 0], xy[:, 1]) > SELF_RADIUS))
        if with_height:
            return np.column_stack([xy[keep], z_floor[keep]]), time.monotonic() - t
        return xy[keep], time.monotonic() - t

    def _remember(self, p: np.ndarray, now: float) -> None:
        """Keep the obstacle points of an odom cloud by 5 cm cell, with when they were seen."""
        px, py = float(self._sm.position[0]), float(self._sm.position[1])
        yaw = float(self._sm.imu_state.rpy[2])
        h = p[:, 2] - (float(self._sm.position[2]) - float(self._sm.body_height))
        far = np.hypot(p[:, 0] - px, p[:, 1] - py) > MEM_NEAR
        q = p[(h > OBSTACLE_BAND[0]) & (h < OBSTACLE_BAND[1]) & far]
        hq = q[:, 2] - (float(self._sm.position[2]) - float(self._sm.body_height))
        cells = np.floor(q[:, :2] / MEM_CELL).astype(np.int32)
        _, first = np.unique(cells, axis=0, return_index=True) if len(q) else (None, [])
        with self._mem_lock:
            # Where the body is now, nothing stands: forget it. Without this the robot was
            # hemmed in by its own memory (a door leaf that had moved, a person's legs) and
            # refused to turn or step back along the very way it had come (2026-11-16).
            n = int(0.24 / MEM_CELL) + 1
            for along in (-0.22, 0.0, 0.22):
                cx, cy = px + along * math.cos(yaw), py + along * math.sin(yaw)
                ci, cj = int(math.floor(cx / MEM_CELL)), int(math.floor(cy / MEM_CELL))
                for i in range(ci - n, ci + n + 1):
                    for j in range(cj - n, cj + n + 1):
                        self._mem.pop((i, j), None)
            for k in first:
                key = (int(cells[k, 0]), int(cells[k, 1]))
                old = self._mem.get(key)
                self._mem[key] = [float(q[k, 0]), float(q[k, 1]), float(hq[k]), now, (old[4] + 1) if old else 1]
            if len(self._mem) > 60000:
                for key in [key for key, v in self._mem.items() if now - v[3] > REMEMBER_S or v[4] < MEM_HITS]:
                    del self._mem[key]

    def _behind(self, s: "RobotState") -> np.ndarray:
        """Remembered obstacles that are now behind the body (where the LiDAR cannot see),
        as body-frame x, y, height. What is in view is the live cloud's business."""
        now = time.monotonic()
        with self._mem_lock:
            if not self._mem:
                return np.zeros((0, 3), dtype=np.float32)
            a = np.asarray(list(self._mem.values()), dtype=np.float32)
        a = a[(now - a[:, 3] < REMEMBER_S) & (a[:, 4] >= MEM_HITS)]
        c, sn = math.cos(math.radians(s.yaw_deg)), math.sin(math.radians(s.yaw_deg))
        dx, dy = a[:, 0] - s.x, a[:, 1] - s.y
        bx, by = c * dx + sn * dy, -sn * dx + c * dy
        m = (bx < 0.0) & (np.hypot(bx, by) < REMEMBER_R)
        return np.stack([bx[m], by[m], a[m, 2]], axis=1)

    @staticmethod
    def _xyz(m) -> np.ndarray:
        raw = np.frombuffer(bytes(m.data), dtype=np.uint8).reshape(-1, m.point_step)
        p = raw[:, 0:12].copy().view(np.float32).reshape(-1, 3)
        p = p[np.isfinite(p).all(axis=1)]
        return p[np.abs(p).sum(axis=1) > 1e-6]       # the real deskewed cloud pads with zeros

    def blocker(self, direction: str) -> str:
        """Where the nearest obstacle in the way is, for the journal."""
        pts, _ = self.obstacles(with_height=True)
        p = geo.nearest_in_path(pts, direction)
        return "" if p is None else f" (LiDAR point at x={p[0]:.2f} y={p[1]:.2f} m in the body frame, {p[2]:.2f} m high)"

    def clearance(self, direction: str) -> float | None:
        """Free distance ahead of the body edge in `direction`; None without a fresh cloud."""
        xy, age = self.obstacles()
        return None if age > LIDAR_STALE_S else geo.clearance(xy, direction)

    def _check(self, code: int, what: str) -> None:
        if code != 0:
            raise BackendError(f"{what} failed with SDK code {code}")

    # ---------------------------------------------------------------- motion
    def stop(self) -> RobotState:
        """StopMove, without the motion lock: it must get through a running command."""
        self.stops += 1
        self._abort.set()
        self._check(self.sport.StopMove(), "StopMove")
        return self.state()

    def _send_move(self, vx: float, vy: float, vyaw: float) -> None:
        self.move_calls += 1
        self.sport.Move(vx, vy, vyaw)

    def _take_motion(self) -> None:
        if not self.motion.acquire(blocking=False):
            raise Busy("another motion command is running")
        self._abort.clear()

    def _end_motion(self, t0: float, result: Motion) -> Motion:
        """Always: StopMove, let the body settle, then the lock goes."""
        try:
            self.sport.StopMove()
            self._wait(lambda s: s.speed < 0.05, 1.5, "the robot to stop")
        except BackendError as e:
            result.detail += f"; after StopMove: {e}"
        finally:
            self.motion.release()
        result.duration_s = round(time.monotonic() - t0, 2)
        return result

    def move(self, direction: str, distance: float, cancel: threading.Event | None = None,
             timeout_s: float | None = None, stop_margin: float = STOP_MARGIN) -> Motion:
        """Walk `distance` metres straight in `direction` (body frame at the start),
        holding the heading and the line, slowing near the target and near
        obstacles. Ends early on an obstacle closer than `stop_margin`."""
        cancel = cancel or threading.Event()
        ux, uy = geo.DIRECTIONS[direction]
        vmax = SPEED[direction]
        timeout_s = timeout_s or 2 * (distance / vmax + 1.0) + 2.0   # the real Go2 starts slower
        self._take_motion()
        t0 = time.monotonic()
        s0 = self.state()
        yaw0 = math.radians(s0.yaw_deg)
        wx, wy = geo.body_to_world(0, 0, yaw0, ux, uy)              # unit vector, world
        nx, ny = -wy, wx                                             # its left normal
        res = None
        w = _Watch()
        tol = max(POS_TOL, 0.05 * distance)          # 5 cm on a metre: no crawling to the last cm
        floor, best, best_t = MIN_SPEED, 0.0, t0     # stall detection, as in turn()
        woke = False
        try:
            while res is None:
                s = self.state()
                now = time.monotonic()
                dx, dy = s.x - s0.x, s.y - s0.y
                along, off = dx * wx + dy * wy, dx * nx + dy * ny
                left = distance - along
                xy, age = self.obstacles()
                w.see(s, age)
                clear = geo.clearance(xy, direction, geo.WATCH_SHRINK) if age < LIDAR_STALE_S else None
                down, blind = w.down_for(s, now), w.blind_for(clear is None, now)
                if cancel.is_set():
                    res = Motion("cancelled", "the request was cancelled")
                elif self._abort.is_set():
                    res = Motion("stopped", "stop was called")
                elif down > DOWN_GRACE_S:
                    res = Motion("error", f"robot not standing or its state lost for {down:.1f} s "
                                          f"({describe(s)})")
                elif left < tol:
                    res = Motion("done", "reached the target")
                elif now - t0 > timeout_s:
                    res = (Motion("done", f"close enough: {along:.2f} of {distance:.2f} m")
                           if along >= CLOSE_ENOUGH * distance
                           else Motion("timeout", f"not there after {timeout_s:.1f} s"))
                elif blind > HOLD_S:
                    res = Motion("error", f"no fresh LiDAR cloud for {blind:.1f} s "
                                          f"(the last one is {age:.2f} s old)")
                elif down or clear is None:
                    w.holds += 1                                       # hold still, wait for data
                    self._send_move(0.0, 0.0, 0.0)
                    time.sleep(TICK)
                elif clear < stop_margin:
                    res = Motion("blocked", f"obstacle {clear:.2f} m ahead of the body"
                                            + self.blocker(direction))
                else:
                    if best == 0.0 and not woke and now - t0 > WAKE_S:
                        woke = True                                    # commands ignored from the start:
                        self.sport.BalanceStand()                      # the robot is not in a walking mode
                    if along > best + 0.01:
                        best, best_t = along, now
                    elif now - best_t > STALL_S:                       # the real robot ignores a small
                        floor, best_t = min(0.35, floor + 0.08), now   # speed: push a little harder
                    v = min(vmax, 1.2 * left + 0.05, 0.8 * (clear - stop_margin) + 0.05)
                    v = max(v, min(floor, vmax))
                    side = max(-0.15, min(0.15, -1.0 * off))          # back onto the line
                    yaw = math.radians(s.yaw_deg)
                    vyaw = max(-0.5, min(0.5, 1.5 * geo.wrap(yaw0 - yaw)))
                    gx, gy = v * wx + side * nx, v * wy + side * ny    # world velocity
                    c, sn = math.cos(yaw), math.sin(yaw)
                    self._send_move(c * gx + sn * gy, -sn * gx + c * gy, vyaw)
                    time.sleep(TICK)
        finally:
            res = self._end_motion(t0, res or Motion("error", "motion loop failed"))
            res.diag = w.to_json()
        s = self.state()
        res.moved_m = round((s.x - s0.x) * wx + (s.y - s0.y) * wy, 3)
        res.clearance_m = self.clearance(direction)
        return res

    def turn(self, degrees: float, cancel: threading.Event | None = None,
             timeout_s: float | None = None) -> Motion:
        """Turn in place by `degrees` (positive = left), closed loop on IMU yaw."""
        cancel = cancel or threading.Event()
        target = math.radians(degrees)
        timeout_s = timeout_s or abs(target) / 0.4 * 1.5 + 3.0
        self._take_motion()
        t0 = time.monotonic()
        last = math.radians(self.state().yaw_deg)
        turned = 0.0                                                 # unwrapped
        res = None
        w = _Watch()
        floor, best, best_t = TURN_RATE[0], 0.0, t0                  # stall detection
        woke = False
        try:
            while res is None:
                s = self.state()
                now = time.monotonic()
                w.see(s)
                yaw = math.radians(s.yaw_deg)
                turned += geo.wrap(yaw - last)
                last = yaw
                err = target - turned
                down = w.down_for(s, now)
                if cancel.is_set():
                    res = Motion("cancelled", "the request was cancelled")
                elif self._abort.is_set():
                    res = Motion("stopped", "stop was called")
                elif down > DOWN_GRACE_S:
                    res = Motion("error", f"robot not standing or its state lost for {down:.1f} s "
                                          f"({describe(s)})")
                elif abs(err) < YAW_TOL:
                    res = Motion("done", "reached the heading")
                elif now - t0 > timeout_s:
                    res = (Motion("done", f"close enough: {math.degrees(turned):.0f} of {degrees:.0f} deg")
                           if abs(turned) >= CLOSE_ENOUGH * abs(target)
                           else Motion("timeout", f"not there after {timeout_s:.1f} s"))
                elif down:
                    w.holds += 1
                    self._send_move(0.0, 0.0, 0.0)
                    time.sleep(TICK)
                else:
                    if best == 0.0 and not woke and now - t0 > WAKE_S:
                        woke = True
                        self.sport.BalanceStand()
                    if abs(turned) > best + math.radians(1.0):
                        best, best_t = abs(turned), now
                    elif now - best_t > STALL_S:                     # stuck in the deadband: push harder
                        floor, best_t = min(TURN_RATE[1], floor + 0.15), now
                    rate = max(floor, min(TURN_RATE[1], 2.5 * abs(err)))
                    self._send_move(0.0, 0.0, math.copysign(rate, err))
                    time.sleep(TICK)
        finally:
            res = self._end_motion(t0, res or Motion("error", "motion loop failed"))
            res.diag = w.to_json()
        turned += geo.wrap(math.radians(self.state().yaw_deg) - last)
        res.turned_deg = round(math.degrees(turned), 1)
        return res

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
            # The real Go2 (mcf firmware) stays in mode 0 ("idle") when it lies down; the
            # height says it is down.
            return self._wait(lambda s: s.mode in ("lying", "idle", "damping") and s.body_height < LIE_HEIGHT,
                              5.0, "lying down")

    # ---------------------------------------------------------------- camera
    def capture(self) -> Frame:
        s = self._require_connected()
        code, data = self.video.GetImageSample()
        if code != 0:
            # The real Go2's video RPC sometimes stops answering one client (SDK code 3104,
            # timeout) while answering a fresh one at once: reconnect and ask again.
            self.video = VideoClient()
            self.video.SetTimeout(self.rpc_timeout)
            self.video.Init()
            code, data = self.video.GetImageSample()
        self._check(code, "GetImageSample")
        jpeg = bytes(data)
        im = PILImage.open(io.BytesIO(jpeg))
        w, h = im.size
        if w > MAX_FRAME[0] or h > MAX_FRAME[1]:
            # The real front camera gives 1920x1080; Jev refuses that size ("Invalid image
            # dimensions") and the agent needs no more: the sim's 1280x720.
            im = im.convert("RGB")
            im.thumbnail(MAX_FRAME)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=85)
            jpeg, (w, h) = buf.getvalue(), im.size
        f = Frame(uuid.uuid4().hex[:12], jpeg, w, h, time.time(), s.x, s.y, s.yaw_deg, s.body_height)
        self.frames.add(f)
        return f
