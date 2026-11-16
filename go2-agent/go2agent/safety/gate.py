"""The deterministic half of L2: rules in code that always have the last word.

Every motor tool asks the gate before anything is sent. A failed rule blocks
the call outright -- no model is consulted, nothing reaches the robot. All
rules are evaluated (not just up to the first failure) so the journal shows
the full picture; the reason given back is the first failure in rule order.

The semantic half (Jev screening of risky calls, step 5 of the plan) will sit
after these rules and can only make a decision stricter, never looser.
`stop` never goes through the gate.
"""
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field

import numpy as np

from .. import geometry as geo
from ..world import World

FOOTPRINT = 0.20       # m: the base must stay this far inside the apartment
BACK_BLIND = 0.30      # m: the most the robot backs up when its LiDAR cannot see behind
PATH_MARGIN = 0.35     # m: free space beyond the end of a move, from the body edge
LIDAR_FRESH_S = 0.5


@dataclass
class Check:
    rule: str
    ok: bool
    detail: str


@dataclass
class Decision:
    checks: list[Check] = field(default_factory=list)

    @property
    def allowed(self) -> bool:
        return all(c.ok for c in self.checks)

    @property
    def reason(self) -> str:
        return next((c.detail for c in self.checks if not c.ok), "")

    def add(self, rule: str, ok: bool, detail: str) -> bool:
        self.checks.append(Check(rule, bool(ok), detail))
        return ok

    def to_json(self) -> list[dict]:
        return [asdict(c) for c in self.checks]


class RateLimit:
    """At most `calls` motor commands in any `window_s` seconds: a runaway
    agent loop gets cut off instead of driving the robot back and forth."""

    def __init__(self, calls: int = 30, window_s: float = 60.0, clock=time.monotonic):
        self.calls, self.window_s, self.clock = calls, window_s, clock
        self._t: deque[float] = deque()

    def _trim(self, now: float) -> None:
        while self._t and now - self._t[0] > self.window_s:
            self._t.popleft()

    def available(self) -> bool:
        self._trim(self.clock())
        return len(self._t) < self.calls

    def take(self) -> None:
        self._t.append(self.clock())


class SafetyGate:
    def __init__(self, world: World, no_go: list[dict] | None = None,
                 rate: RateLimit | None = None, path_margin: float = PATH_MARGIN):
        self.world = world
        self.no_go = no_go or []      # [{"name", "x": [x0, x1], "y": [y0, y1]}]
        self.rate = rate or RateLimit()
        self.path_margin = path_margin
        self.rear_blind = False       # set for the real Go2: its LiDAR does not see behind the body

    # -------------------------------------------------------------- geofence
    def _inside(self, x: float, y: float) -> bool:
        return any(b["x"][0] <= x <= b["x"][1] and b["y"][0] <= y <= b["y"][1]
                   for b in self.world.rooms.values())

    def _zone(self, x: float, y: float) -> str | None:
        for z in self.no_go:
            if z["x"][0] <= x <= z["x"][1] and z["y"][0] <= y <= z["y"][1]:
                return z.get("name", "no-go zone")
        return None

    def geofence(self, x0: float, y0: float, x1: float, y1: float) -> tuple[bool, str]:
        """The base, with FOOTPRINT around it, stays inside the rooms and out of
        no-go zones along the whole straight segment."""
        n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 0.05) + 1)
        ring = [(0.0, 0.0)] + [(FOOTPRINT * math.cos(a), FOOTPRINT * math.sin(a))
                               for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
        for t in np.linspace(0.0, 1.0, n):
            px, py = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
            for ox, oy in ring:
                if not self._inside(px + ox, py + oy):
                    return False, (f"the path leaves the apartment near ({px:.1f}, {py:.1f}); "
                                   f"the map's rooms end there")
                zone = self._zone(px + ox, py + oy)
                if zone:
                    return False, f"the path enters the no-go zone '{zone}' near ({px:.1f}, {py:.1f})"
        return True, f"({x1:.1f}, {y1:.1f}) is inside {self.world.room_of(x1, y1)}"

    # ----------------------------------------------------------------- rules
    def _common(self, d: Decision, state, busy: bool, need_standing: bool) -> None:
        d.add("connected", state.connected,
              "robot state is live" if state.connected
              else f"no robot state for {state.age_s:.1f} s; the robot or the link is down")
        if need_standing:
            d.add("standing", state.standing,
                  "standing" if state.standing
                  else f"the robot is not standing (mode {state.mode}); call stand_up first")
        d.add("one_at_a_time", not busy,
              "no other motion running" if not busy
              else "another motion command is still running; wait for it or call stop")

    def _rate(self, d: Decision, spend: bool = True) -> Decision:
        """Last, and only spent when everything else passed. The legs of a go_to
        are not counted: the go_to itself was."""
        if not spend:
            return d
        ok = self.rate.available()
        d.add("rate_limit", ok, f"under {self.rate.calls} motor commands per {self.rate.window_s:.0f} s"
              if ok else f"more than {self.rate.calls} motor commands in {self.rate.window_s:.0f} s; "
                         f"slow down and re-plan")
        if d.allowed:
            self.rate.take()
        return d

    def check_posture(self, state, busy: bool, spend: bool = True) -> Decision:
        """stand_up / lie_down."""
        d = Decision()
        self._common(d, state, busy, need_standing=False)
        return self._rate(d, spend)

    def check_go_to(self, state, busy: bool, spend: bool = True) -> Decision:
        """The route as a whole; each leg is checked again as it starts."""
        d = Decision()
        self._common(d, state, busy, need_standing=True)
        return self._rate(d, spend)

    def check_move(self, state, obstacles: np.ndarray, lidar_age: float, busy: bool,
                   direction: str, distance: float, margin: float | None = None,
                   spend: bool = True) -> Decision:
        """margin: free space wanted beyond the end. A go_to leg ends at a named
        place, often facing furniture on purpose, and asks for less."""
        margin = self.path_margin if margin is None else margin
        d = Decision()
        self._common(d, state, busy, need_standing=True)
        ux, uy = geo.DIRECTIONS[direction]
        tx, ty = geo.body_to_world(state.x, state.y, math.radians(state.yaw_deg),
                                   ux * distance, uy * distance)
        d.add("geofence", *self.geofence(state.x, state.y, tx, ty))
        if self.rear_blind and direction == "back":
            d.add("rear_blind", distance <= BACK_BLIND + 1e-6,
                  f"a step back of {distance:.2f} m into space the LiDAR cannot see" if distance <= BACK_BLIND + 1e-6
                  else f"the LiDAR does not see behind the robot: walking {distance:.1f} m backwards would be blind. "
                       f"At most {BACK_BLIND:.1f} m back at a time; to go that way, turn round and walk forward")
        if d.add("lidar_fresh", lidar_age < LIDAR_FRESH_S,
                 "LiDAR cloud is fresh" if lidar_age < LIDAR_FRESH_S
                 else "no fresh LiDAR cloud; moving blind is not allowed"):
            clear = geo.clearance(obstacles, direction)
            need = distance + margin
            d.add("path_clear", clear >= need,
                  f"{_m(clear)} free {direction}, {need:.2f} m needed" if clear >= need
                  else f"only {_m(clear)} free {direction}; {distance:.1f} m plus "
                       f"{margin:.2f} m margin needs {need:.2f} m. Choose a shorter "
                       f"distance or another direction")
        return self._rate(d, spend)

    def check_turn(self, state, obstacles: np.ndarray, lidar_age: float, busy: bool,
                   spend: bool = True, degrees: float | None = None) -> Decision:
        """degrees: the turn asked for (+ = left). With it the rule is what the body really
        sweeps turning that far; without it (a full look around) the whole circle."""
        d = Decision()
        self._common(d, state, busy, need_standing=True)
        if d.add("lidar_fresh", lidar_age < LIDAR_FRESH_S,
                 "LiDAR cloud is fresh" if lidar_age < LIDAR_FRESH_S
                 else "no fresh LiDAR cloud; moving blind is not allowed"):
            room, p = geo.turn_margin(obstacles)
            if room < 0 and degrees is not None:
                fits, q = geo.turn_sweep(obstacles, degrees)
                if fits:
                    d.add("turn_clear", True, f"the body clears everything turning {abs(degrees):.0f} degrees "
                                              f"(nearest thing {math.hypot(p[0], p[1]):.2f} m from the centre)")
                else:
                    side = "left" if q[1] > 0 else "right"
                    where = "ahead" if q[0] > 0.1 else "behind" if q[0] < -0.1 else "beside"
                    d.add("turn_clear", False,
                          f"turning {abs(degrees):.0f} degrees {'left' if degrees > 0 else 'right'} the body "
                          f"would touch something {math.hypot(q[0], q[1]):.2f} m away, {where} on the {side}. "
                          f"Turn the other way, turn less, or step away from it first")
            elif room >= 0:
                d.add("turn_clear", True, f"{_m(room)} to spare turning in place")
            else:
                low = obstacles.shape[1] > 2 and p[2] < geo.LOW_H
                need = geo.TURN_RADIUS_LOW if low else geo.TURN_RADIUS
                d.add("turn_clear", False,
                      f"an obstacle is {math.hypot(p[0], p[1]):.2f} m from the body centre; turning "
                      f"in place needs {need:.2f} m. Move away from it first")
        return self._rate(d, spend)


def _m(v: float) -> str:
    return "unlimited" if math.isinf(v) else f"{v:.2f} m"
