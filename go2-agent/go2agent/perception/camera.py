"""Where a box in the camera frame is on the floor: code, not Jev.

Jev says whether the target is in the frame and draws a box around it. How
far and in which direction that is comes from the camera's geometry, and is
checked against the LiDAR:

- direction from the box centre: the front camera is a level pinhole camera
  (Go2: 1280x720, vertical FOV 58 deg, at the front of the body, at body
  height);
- distance from the box's bottom edge, assuming the thing stands on the
  floor: a point v below the horizon is at depth h / tan(phi). It only works
  below the horizon, and nothing closer than ~0.6 m is in view at all;
- the LiDAR's nearest return within a few degrees of that direction. It
  replaces the camera's estimate only when it plausibly is the same thing:
  not farther than the camera says (the LiDAR's rows, 6 deg apart, can pass
  over something low and hit what stands behind it), not much nearer, and
  not higher than the top of the box. Otherwise the camera's estimate stays.
"""
import math
from dataclasses import dataclass

import numpy as np

CAM_X = 0.34                  # camera ahead of the base, metres (patch_model.py: front_camera)
VFOV = 58.0                   # degrees
ASPECT = 16 / 9
HFOV = 2 * math.degrees(math.atan(math.tan(math.radians(VFOV / 2)) * ASPECT))
EDGE = 0.985                  # a bottom edge this low is cut off by the frame
SECTOR = 5.0                  # degrees either side of the bearing for the LiDAR check
AGREE = 0.30                  # the LiDAR may be up to this much nearer than the camera says ...
BEYOND = 0.10                 # ... and only this much farther
ABOVE = 0.10                  # m a LiDAR hit may be above the box's top and still be the same thing


@dataclass
class Sighting:
    bearing_deg: float                 # + = left of straight ahead
    distance_m: float | None           # from the camera (the front of the body), horizontal
    source: str                        # floor | lidar | floor+lidar | floor (lidar disagrees) | none
    cut_off: bool                      # the box reaches the bottom of the frame: nearer than this
    x: float | None = None             # where that is in the odom frame
    y: float | None = None

    def to_json(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in vars(self).items()}


def bearing(cx: float) -> float:
    """Normalised horizontal box centre (0 left .. 1 right) -> degrees, + = left."""
    return math.degrees(math.atan((0.5 - cx) * 2 * math.tan(math.radians(HFOV / 2))))


def floor_depth(bottom: float, height: float) -> float | None:
    """Normalised bottom edge (0 top .. 1 bottom) -> forward depth of that floor
    point from the camera; None at or above the horizon."""
    t = (bottom - 0.5) * 2 * math.tan(math.radians(VFOV / 2))
    return height / t if t > 1e-3 else None


def lidar_hit(obstacles: np.ndarray, bearing_deg: float, sector: float = SECTOR) -> tuple[float, float] | None:
    """Nearest LiDAR return (body frame, with heights) within `sector` of the
    bearing: horizontal distance from the camera, and its height."""
    if not len(obstacles):
        return None
    dx, dy = obstacles[:, 0] - CAM_X, obstacles[:, 1]
    ang = np.degrees(np.arctan2(dy, dx))
    m = np.nonzero((np.abs(ang - bearing_deg) <= sector) & (dx > 0))[0]
    if not len(m):
        return None
    r = np.hypot(dx[m], dy[m])
    k = int(np.argmin(r))
    h = float(obstacles[m[k], 2]) if obstacles.shape[1] > 2 else 0.0
    return float(r[k]), h


def lidar_range(obstacles: np.ndarray, bearing_deg: float, sector: float = SECTOR) -> float | None:
    hit = lidar_hit(obstacles, bearing_deg, sector)
    return None if hit is None else hit[0]


def locate(box: tuple[float, float, float, float], height: float, obstacles: np.ndarray,
           x: float, y: float, yaw_deg: float) -> Sighting:
    """box: (left, top, right, bottom), normalised. Pose of the base when the
    frame was taken."""
    l, t, r, b = box
    br = bearing((l + r) / 2)
    depth = floor_depth(b, height)
    cam = None
    if depth is not None:
        cam = depth / math.cos(math.radians(br))         # along the ray, still horizontal
    cut = b >= EDGE
    hit = lidar_hit(obstacles, br)
    lid = None if hit is None else hit[0]
    if cam is not None:
        tv = 2 * math.tan(math.radians(VFOV / 2))
        top_h = height - depth * (t - 0.5) * tv        # how high the box reaches, at that depth
    if cam is not None and hit is not None and cam * (1 - AGREE) <= lid <= cam * (1 + BEYOND) \
            and hit[1] <= top_h + ABOVE:
        d, src = lid, "floor+lidar"
    elif cam is not None and lid is not None and lid < cam * (1 - AGREE):
        d, src = cam, "floor (lidar sees something nearer)"
    elif cam is not None:
        d, src = cam, "floor"
    elif lid is not None:                                # above the horizon: on furniture
        d, src = lid, "lidar"
    else:
        d, src = None, "none"
    s = Sighting(round(br, 1), None if d is None else round(d, 2), src, cut)
    if d is not None:
        a = math.radians(yaw_deg + br)
        cx, cy = x + CAM_X * math.cos(math.radians(yaw_deg)), y + CAM_X * math.sin(math.radians(yaw_deg))
        s.x, s.y = round(cx + d * math.cos(a), 2), round(cy + d * math.sin(a), 2)
    return s
