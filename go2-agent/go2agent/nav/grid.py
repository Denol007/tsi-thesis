"""Local obstacle map from the LiDAR, and A* through it.

The waypoint graph (graph.py) decides which rooms and doorways to go
through; this decides how to cross a room without walking into what is
lying in it. Both are plain code: the model never sees a coordinate.

- The grid covers the map's rooms at 5 cm, in the odom frame. Every LiDAR
  return in the obstacle height band marks its cell with the time it was
  seen and how high it reaches. A cell counts as occupied for MEMORY_S after
  its last hit, so something that drops into the blind zone next to the body
  is not forgotten at once.
- Obstacles are inflated by how they can hurt the robot: anything taller
  than LOW_H by R_TALL (half the body width plus margin; what is straight ahead
  at the end of a segment is the L2 path check's job), low things --
  a shoe, a toy -- only by R_LOW, since only the feet can touch them.
- A* runs inside one room's rectangle (legs never leave a room; doorways are
  crossed straight by the graph), with a cost for passing close to things,
  and the result is shortened to a few straight segments by line of sight.
"""
import heapq
import math
import threading
import time

import numpy as np

from ..geometry import LOW_H
from ..world import World

RES = 0.05            # m per cell
MEMORY_S = 4.0        # an occupied cell lasts this long after its last hit
R_TALL = 0.32         # m from the base to anything taller: half the body width plus margin
R_LOW = 0.25          # m from the base to anything low: the feet clear it
SOFT = 0.30           # m beyond the inflation where passing is still penalised
SOFT_COST = 4.0       # extra cost per cell at the inflation edge, fading to 0 at SOFT
GOAL_SLACK = 0.30     # m: a goal inside the inflation is replaced by a free cell this close
START_SLACK = 0.30    # m: inflation around the start is ignored, to walk away from things


class ObstacleGrid:
    def __init__(self, world: World, margin: float = 0.5):
        xs = [v for r in world.rooms.values() for v in r["x"]]
        ys = [v for r in world.rooms.values() for v in r["y"]]
        self.x0, self.y0 = min(xs) - margin, min(ys) - margin
        self.nx = int(math.ceil((max(xs) + margin - self.x0) / RES))
        self.ny = int(math.ceil((max(ys) + margin - self.y0) / RES))
        self.world = world
        self.last = np.full((self.nx, self.ny), -math.inf)     # time of the last hit
        self.height = np.zeros((self.nx, self.ny), dtype=np.float32)
        self.lock = threading.Lock()
        self.frames = 0

    # ---------------------------------------------------------------- cells
    def cell(self, x: float, y: float) -> tuple[int, int]:
        return int((x - self.x0) / RES), int((y - self.y0) / RES)

    def centre(self, i: int, j: int) -> tuple[float, float]:
        return self.x0 + (i + 0.5) * RES, self.y0 + (j + 0.5) * RES

    # -------------------------------------------------------------- mapping
    def integrate(self, pts: np.ndarray, x: float, y: float, yaw_deg: float, t: float | None = None) -> None:
        """Add one cloud: body-frame obstacle points (x, y, height above the
        floor) seen from the pose (x, y, yaw)."""
        if not len(pts):
            return
        t = time.monotonic() if t is None else t
        c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        wx = x + c * pts[:, 0] - s * pts[:, 1]
        wy = y + s * pts[:, 0] + c * pts[:, 1]
        i = ((wx - self.x0) / RES).astype(int)
        j = ((wy - self.y0) / RES).astype(int)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        i, j, h = i[ok], j[ok], pts[ok, 2]
        with self.lock:
            fresh = self.last[i, j] < t - MEMORY_S
            self.height[i[fresh], j[fresh]] = 0.0                 # an old cell starts over
            self.last[i, j] = t
            np.maximum.at(self.height, (i, j), h)
            self.frames += 1

    def occupied(self, now: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Boolean grids: tall obstacles, low obstacles."""
        now = time.monotonic() if now is None else now
        with self.lock:
            occ = self.last > now - MEMORY_S
            tall = occ & (self.height >= LOW_H)
        return tall, occ & ~tall

    def clearance(self, now: float | None = None) -> np.ndarray:
        """Per cell: how far the base is from being too close to anything
        (negative = inside an inflated obstacle). Capped at SOFT."""
        tall, low = self.occupied(now)
        out = np.full((self.nx, self.ny), SOFT, dtype=np.float32)
        nx, ny = self.nx, self.ny
        for grid, r in ((tall, R_TALL), (low, R_LOW)):
            if not grid.any():
                continue
            reach = int(math.ceil((r + SOFT) / RES))
            for di in range(-reach, reach + 1):
                for dj in range(-reach, reach + 1):
                    d = math.hypot(di, dj) * RES - r
                    if d >= SOFT:
                        continue
                    # cells (i+di, j+dj) are d from an obstacle at (i, j)
                    src = grid[max(0, -di):nx - max(0, di), max(0, -dj):ny - max(0, dj)]
                    dst = out[max(0, di):nx - max(0, -di), max(0, dj):ny - max(0, -dj)]
                    np.minimum(dst, np.where(src, np.float32(d), np.float32(SOFT)), out=dst)
        return out

    # ------------------------------------------------------------- planning
    def plan(self, start: tuple[float, float], goal: tuple[float, float], room: dict,
             inset: float = 0.2, now: float | None = None) -> list[tuple[float, float]] | None:
        """Straight segments from start to goal inside `room` (its x/y bounds,
        kept `inset` metres away from them), around inflated obstacles.
        Returns the corner points after the start, goal last; None if there is
        no way through."""
        clear = self.clearance(now)
        i0, j0 = self.cell(*start)
        gi, gj = self.cell(*goal)
        lo_i, lo_j = self.cell(room["x"][0] + inset, room["y"][0] + inset)
        hi_i, hi_j = self.cell(room["x"][1] - inset, room["y"][1] - inset)

        k_in = int(START_SLACK / RES)

        def inside(i, j):
            """In the room (kept off its edges), or near the start or the goal: a robot
            standing in a doorway, or a place by the wall, must still get out or in."""
            return (lo_i <= i <= hi_i and lo_j <= j <= hi_j) or \
                (i - i0) ** 2 + (j - j0) ** 2 <= k_in ** 2 or (i - gi) ** 2 + (j - gj) ** 2 <= k_in ** 2

        free = clear >= 0
        # Walk away from whatever the robot already stands next to.
        k = int(START_SLACK / RES)
        a0, a1 = max(i0 - k, 0), min(i0 + k + 1, self.nx)
        b0, b1 = max(j0 - k, 0), min(j0 + k + 1, self.ny)
        free[a0:a1, b0:b1] |= np.hypot(*np.meshgrid(np.arange(a0, a1) - i0, np.arange(b0, b1) - j0,
                                                    indexing="ij")) * RES <= START_SLACK
        # A goal the inflation swallowed (a place facing furniture on purpose):
        # aim for the nearest free cell, the last stretch is checked like any move.
        if not free[gi, gj]:
            k = int(GOAL_SLACK / RES)
            best = None
            for di in range(-k, k + 1):
                for dj in range(-k, k + 1):
                    a, b = gi + di, gj + dj
                    if 0 <= a < self.nx and 0 <= b < self.ny and free[a, b] and inside(a, b) \
                            and math.hypot(di, dj) * RES <= GOAL_SLACK:
                        d = math.hypot(di, dj)
                        if best is None or d < best[0]:
                            best = (d, a, b)
            if best is None:
                return None
            gi, gj = best[1], best[2]
        if not inside(i0, j0) and not (0 <= i0 < self.nx and 0 <= j0 < self.ny):
            return None

        # A*, 8-connected, octile heuristic.
        def h(i, j):
            dx, dy = abs(i - gi), abs(j - gj)
            return (dx + dy) + (math.sqrt(2) - 2) * min(dx, dy)

        steps = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                 (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]
        g = {(i0, j0): 0.0}
        prev = {(i0, j0): None}
        heap = [(h(i0, j0), 0.0, i0, j0)]
        while heap:
            _, gc, i, j = heapq.heappop(heap)
            if (i, j) == (gi, gj):
                break
            if gc > g[(i, j)]:
                continue
            for di, dj, w in steps:
                a, b = i + di, j + dj
                if not (inside(a, b) or (a, b) == (gi, gj)) or not free[a, b]:
                    continue
                pen = SOFT_COST * max(0.0, SOFT - float(clear[a, b])) / SOFT
                nc = gc + w * (1.0 + pen)
                if nc < g.get((a, b), math.inf):
                    g[(a, b)] = nc
                    prev[(a, b)] = (i, j)
                    heapq.heappush(heap, (nc + h(a, b), nc, a, b))
        if (gi, gj) not in prev:
            return None
        cells, c = [], (gi, gj)
        while c is not None:
            cells.append(c)
            c = prev[c]
        cells.reverse()
        corners = self._shorten(cells, free)
        pts = [self.centre(*c) for c in corners[1:]]
        if pts and (gi, gj) == self.cell(*goal):
            pts[-1] = goal                                       # exact goal, not its cell centre
        return pts or [goal]

    def _line_free(self, a: tuple[int, int], b: tuple[int, int], free: np.ndarray) -> bool:
        n = max(abs(b[0] - a[0]), abs(b[1] - a[1]))
        for k in range(n + 1):
            i = round(a[0] + (b[0] - a[0]) * k / max(n, 1))
            j = round(a[1] + (b[1] - a[1]) * k / max(n, 1))
            if not free[i, j]:
                return False
        return True

    def _shorten(self, cells: list[tuple[int, int]], free: np.ndarray) -> list[tuple[int, int]]:
        """Keep only the corners: from each kept cell, jump to the farthest cell
        still in straight line of sight."""
        out, k = [cells[0]], 0
        while k < len(cells) - 1:
            far = k + 1
            for m in range(len(cells) - 1, k, -1):
                if self._line_free(cells[k], cells[m], free):
                    far = m
                    break
            out.append(cells[far])
            k = far
        return out
