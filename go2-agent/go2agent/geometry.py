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
CORRIDOR = SIDE + 0.07          # half-width swept by forward/back motion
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


def _in_path(pts: np.ndarray, direction: str) -> tuple[np.ndarray, np.ndarray]:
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
    return (ahead > -0.02) & (across < half), ahead


def clearance(xy: np.ndarray, direction: str) -> float:
    """Free distance from the body's edge to the nearest obstacle the body would
    sweep moving straight in `direction`. inf when nothing is in the way."""
    m, ahead = _in_path(xy, direction)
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


def wrap(a: float) -> float:
    """Angle to (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def body_to_world(x: float, y: float, yaw: float, bx: float, by: float) -> tuple[float, float]:
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * bx - s * by, y + s * bx + c * by
