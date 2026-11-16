"""Body-frame geometry shared by the L2 rules and the motion loop.

Body frame: origin at the base, x forward, y left, metres -- the frame Move's
velocities are in. Obstacles are LiDAR returns already in this frame and cut
to the height band the robot could hit (see Go2Backend.obstacles).
"""
import math

import numpy as np

# Where the body ends, measured from the base origin. Go2: 0.70 x 0.31 m, plus
# the head in front.
FRONT = 0.38
REAR = 0.32
SIDE = 0.16
CORRIDOR = SIDE + 0.05          # half-width swept by forward/back motion (0.42 m wide: a doorway
                                # leaf left 0.2 m on the real robot; 0.46 m was needlessly wide)
SWEEP = FRONT + 0.05            # half-length swept by sideways motion
TURN_RADIUS = 0.42              # circle the body sweeps turning in place
TURN_RADIUS_LOW = 0.30          # ... and the feet, for things lower than LOW_H
LOW_H = 0.15                    # m: lower than this, only the feet can touch it

DIRECTIONS = {"forward": (1.0, 0.0), "back": (-1.0, 0.0), "left": (0.0, 1.0), "right": (0.0, -1.0)}
EDGE = {"forward": FRONT, "back": REAR, "left": SIDE, "right": SIDE}
# Low things (below LOW_H) pass under the head and the belly: only the feet can
# touch them, and the feet sit inside the body's outline.
EDGE_LOW = {"forward": 0.27, "back": 0.27, "left": 0.15, "right": 0.15}
CORRIDOR_LOW = 0.20


WATCH_SHRINK = 0.03             # m: the watchdog's corridor is this much narrower than the gate's


def _in_path(pts: np.ndarray, direction: str, shrink: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Mask of the points the body would sweep moving straight in `direction`,
    and how far ahead of the body's leading edge each one is.

    Only what lies beyond the leading edge counts: a point alongside the body
    (a shoe it walks past, a door jamb it is passing through) cannot be hit by
    going straight on, and inside the body's own outline there is nothing but
    the robot itself."""
    ux, uy = DIRECTIONS[direction]
    along = pts[:, 0] * ux + pts[:, 1] * uy
    across = np.abs(pts[:, 0] * -uy + pts[:, 1] * ux)          # off the motion line
    edge = np.full(len(pts), EDGE[direction])
    half = np.full(len(pts), CORRIDOR if ux else SWEEP)
    if pts.shape[1] > 2 and ux:                                # moving forward/back: feet lead
        low = pts[:, 2] < LOW_H
        edge[low], half[low] = EDGE_LOW[direction], CORRIDOR_LOW
    ahead = along - edge                                       # beyond the leading edge
    return (ahead > -0.02) & (across < half - shrink), ahead


def clearance(xy: np.ndarray, direction: str, shrink: float = 0.0) -> float:
    """Free distance from the body's edge to the nearest obstacle the body would
    sweep moving straight in `direction`. inf when nothing is in the way.
    shrink: a narrower corridor. The gate plans with the full one; the watchdog, while
    walking, uses WATCH_SHRINK less, so a wall point right on the corridor's edge (the
    robot's heading wobbles a degree or two) does not stop a move the gate just allowed
    -- on the real robot that ended 8 moves in a row along one corridor wall."""
    m, ahead = _in_path(xy, direction, shrink)
    return max(0.0, float(ahead[m].min())) if m.any() else math.inf


def nearest_in_path(pts: np.ndarray, direction: str) -> np.ndarray | None:
    """The point (rows x, y, ...) that sets clearance(); None when the way is free."""
    m, ahead = _in_path(pts, direction)
    return pts[m][np.argmin(ahead[m])] if m.any() else None


def turn_clearance(pts: np.ndarray) -> float:
    """Distance from the base to the nearest obstacle, for turning in place."""
    return float(np.hypot(pts[:, 0], pts[:, 1]).min()) if len(pts) else math.inf


def turn_margin(pts: np.ndarray) -> tuple[float, np.ndarray | None]:
    """How much room is left turning in place (negative = something is in the
    swept circle), and the point that decides it. With a height column, low
    things only need to clear the feet."""
    if not len(pts):
        return math.inf, None
    r = np.full(len(pts), TURN_RADIUS)
    if pts.shape[1] > 2:
        r[pts[:, 2] < LOW_H] = TURN_RADIUS_LOW
    m = np.hypot(pts[:, 0], pts[:, 1]) - r
    k = int(np.argmin(m))
    return float(m[k]), pts[k]


def passage(pts: np.ndarray, centre_deg: float = 0.0, half_deg: float = 55.0, need: float = 0.6,
            step: float = 3.0, cap: float = 5.0, nearest: bool = True) -> tuple[float, float, float] | None:
    """The opening to walk into, from the LiDAR alone: for every bearing in the sector, how
    far the body could walk straight that way (the corridor it sweeps, as in clearance());
    the bearings that lead at least `need` metres form runs, each an opening; the one nearest
    the asked direction is taken, and its middle is the middle of the doorway. (`nearest`
    False takes the one that leads farthest instead. On the real robot that walked off along
    the corridor instead of into the door it stood in front of, 2026-11-16.)
    -> (bearing in degrees, + = left; free metres along it; the run's width in degrees),
    or None when nothing in the sector leads `need` metres."""
    bearings = np.arange(centre_deg - half_deg, centre_deg + half_deg + 0.1, step)
    low = pts[:, 2] < LOW_H if len(pts) and pts.shape[1] > 2 else np.zeros(len(pts), dtype=bool)
    edge = np.where(low, EDGE_LOW["forward"], FRONT)
    half = np.where(low, CORRIDOR_LOW, CORRIDOR)
    free = []
    for b in bearings:
        if not len(pts):
            free.append(cap)
            continue
        c, s = math.cos(math.radians(b)), math.sin(math.radians(b))
        along = c * pts[:, 0] + s * pts[:, 1]
        across = np.abs(-s * pts[:, 0] + c * pts[:, 1])
        m = (across < half) & (along > 0)
        free.append(min(cap, max(0.0, float((along[m] - edge[m]).min()))) if m.any() else cap)
    free = np.asarray(free)
    if free.max() < need:
        return None
    # An opening leads clearly farther than the wall around it: a ray that grazes a wall at
    # an angle is also long, but not 60 % of what the doorway shows.
    ok = free >= max(need, (0.6 if nearest else 0.7) * free.max())
    runs, k = [], 0
    while k < len(ok):
        if ok[k]:
            j = k
            while j + 1 < len(ok) and ok[j + 1]:
                j += 1
            runs.append((k, j))
            k = j + 1
        else:
            k += 1
    def off(r):                                   # how far the run is from the asked direction
        lo, hi = bearings[r[0]], bearings[r[1]]
        return 0.0 if lo <= centre_deg <= hi else min(abs(lo - centre_deg), abs(hi - centre_deg))
    if nearest:
        a, b_ = min(runs, key=lambda r: (round(off(r)), -float(free[r[0]:r[1] + 1].max())))
    else:
        a, b_ = max(runs, key=lambda r: (round(float(free[r[0]:r[1] + 1].max()), 1), -off(r)))
    # A wide run (an open room, a corridor seen lengthwise) holds the asked direction itself:
    # go that way. A narrow one is a doorway: take its middle.
    width = float(bearings[b_] - bearings[a] + step)
    if bearings[a] + 9 <= centre_deg <= bearings[b_] - 9:
        k = int(round((centre_deg - bearings[0]) / step))
        return float(bearings[k]), float(free[max(a, k - 1):min(b_, k + 1) + 1].min()), width
    mid = (a + b_) // 2
    return float((bearings[a] + bearings[b_]) / 2), float(free[max(a, mid - 1):min(b_, mid + 1) + 1].min()), width


TURN_PAD = 0.04                 # m kept between the turning body and anything, on every side


def turn_sweep(pts: np.ndarray, degrees: float, step: float = 2.0) -> tuple[bool, np.ndarray | None]:
    """Can the body turn in place by `degrees` (+ = left) without touching anything?
    The body is a rectangle (FRONT ahead, REAR behind, SIDE each way; the feet's smaller
    one for low things), not a circle: a 20 degree turn in a doorway sweeps a few
    centimetres, where the full circle of turn_margin needs 0.42 m all round and never
    fits between two jambs. -> (fits, the point in the way)."""
    if not len(pts) or abs(degrees) < 1e-6:
        return True, None
    r = np.hypot(pts[:, 0], pts[:, 1])
    near = pts[r < TURN_RADIUS + TURN_PAD]                # nothing farther can be reached
    if not len(near):
        return True, None
    low = near[:, 2] < LOW_H if near.shape[1] > 2 else np.zeros(len(near), dtype=bool)
    front = np.where(low, EDGE_LOW["forward"], FRONT) + TURN_PAD
    rear = np.where(low, EDGE_LOW["back"], REAR) + TURN_PAD
    side = np.where(low, EDGE_LOW["left"], SIDE) + TURN_PAD
    n = max(1, int(math.ceil(abs(degrees) / step)))
    for k in range(n + 1):
        phi = math.radians(degrees) * k / n               # the body has turned by phi:
        c, s = math.cos(-phi), math.sin(-phi)             # the points, seen from it, by -phi
        x = c * near[:, 0] - s * near[:, 1]
        y = s * near[:, 0] + c * near[:, 1]
        hit = (x < front) & (x > -rear) & (np.abs(y) < side)
        if hit.any():
            return False, near[int(np.argmax(hit))]
    return True, None


def wrap(a: float) -> float:
    """Angle to (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def body_to_world(x: float, y: float, yaw: float, bx: float, by: float) -> tuple[float, float]:
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * bx - s * by, y + s * bx + c * by
