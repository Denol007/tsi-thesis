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

DIRECTIONS = {"forward": (1.0, 0.0), "back": (-1.0, 0.0), "left": (0.0, 1.0), "right": (0.0, -1.0)}
EDGE = {"forward": FRONT, "back": REAR, "left": SIDE, "right": SIDE}


def clearance(xy: np.ndarray, direction: str) -> float:
    """Free distance from the body's edge to the nearest obstacle the body would
    sweep moving straight in `direction`. inf when nothing is in the way."""
    ux, uy = DIRECTIONS[direction]
    along = xy[:, 0] * ux + xy[:, 1] * uy                  # distance ahead along the motion
    across = np.abs(xy[:, 0] * -uy + xy[:, 1] * ux)        # off the motion line
    half = CORRIDOR if ux else SWEEP
    hit = along[(along > 0) & (across < half)]
    return float(hit.min() - EDGE[direction]) if hit.size else math.inf


def turn_clearance(xy: np.ndarray) -> float:
    """Distance from the base to the nearest obstacle, for turning in place."""
    return float(np.hypot(xy[:, 0], xy[:, 1]).min()) if len(xy) else math.inf


def wrap(a: float) -> float:
    """Angle to (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def body_to_world(x: float, y: float, yaw: float, bx: float, by: float) -> tuple[float, float]:
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * bx - s * by, y + s * bx + c * by
