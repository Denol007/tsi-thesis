"""Explore mode: a map the robot builds itself, instead of one it is given.

The robot starts knowing nothing about the home: no rooms, no place names. Two
things grow as it goes:

- Places, which only a person can name. "This is the kitchen" -> remember_place
  stores the robot's pose under that name (persisted as JSON).
- The trail: every pose the robot has stood on, about every TRAIL_STEP metres,
  joined to the one before it. Where the robot walked, it can walk again, so a
  route to a remembered place follows the trail back (Dijkstra over it), cut
  down to the points where it bends. Two trail points closer than LINK join too
  (the robot crossed its own path); LINK is under twice the distance the LiDAR
  rules keep from a wall, so two points on either side of one wall never join.

The safety layer still keeps the robot inside the home's outline (SafetyGate
gets the operator's map); the agent never sees that map.
"""
import heapq
import json
import math
import threading
from pathlib import Path

from ..world import Place, World

TRAIL_STEP = 0.25      # m between trail points
LINK = 0.35            # m: trail points this close are joined
ON_TRAIL = 0.8         # m: start and goal must be this close to the trail
SIMPLIFY = 0.10        # m: Douglas-Peucker tolerance when cutting a route to its bends
AREA = {"x": [-15.0, 15.0], "y": [-15.0, 15.0]}   # the obstacle grid's extent without a map


class LearnedWorld(World):
    """A World with no rooms whose places are the ones a person named."""

    def __init__(self, path: Path | None = None):
        super().__init__([], {}, "odom")
        self.path = Path(path) if path else None
        if self.path and self.path.exists():
            for p in json.loads(self.path.read_text())["places"]:
                self.places[p["name"]] = Place(**p)

    def remember(self, name: str, x: float, y: float, yaw: float, description: str) -> Place:
        p = Place(name, round(x, 3), round(y, 3), round(yaw, 1), "", description)
        self.places[name] = p
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.to_json(), indent=1))
        return p

    def to_json(self) -> dict:
        return {"frame": self.frame, "places": [vars(p) for p in self.places.values()], "rooms": {}}


class Trail:
    """Where the robot has stood, as a graph to walk back along."""

    def __init__(self, step: float = TRAIL_STEP, link: float = LINK):
        self.step, self.link = step, link
        self.pts: list[tuple[float, float]] = []
        self.edges: dict[int, set[int]] = {}
        self.lock = threading.Lock()

    def add(self, x: float, y: float) -> None:
        with self.lock:
            if self.pts and math.hypot(x - self.pts[-1][0], y - self.pts[-1][1]) < self.step:
                return
            i = len(self.pts)
            self.pts.append((x, y))
            self.edges[i] = set()
            for j, (a, b) in enumerate(self.pts[:-1]):
                if j == i - 1 or math.hypot(x - a, y - b) < self.link:
                    self.edges[i].add(j)
                    self.edges[j].add(i)

    def nearest(self, x: float, y: float) -> tuple[int | None, float]:
        with self.lock:
            if not self.pts:
                return None, math.inf
            i = min(range(len(self.pts)), key=lambda k: math.hypot(self.pts[k][0] - x, self.pts[k][1] - y))
            return i, math.hypot(self.pts[i][0] - x, self.pts[i][1] - y)

    def route(self, start: tuple[float, float], goal: tuple[float, float]) -> list[tuple[float, float]] | None:
        """Points from near `start` to `goal` along the trail, goal last; None when
        either end is off the trail or the trail does not join them."""
        a, da = self.nearest(*start)
        b, db = self.nearest(*goal)
        if a is None or da > ON_TRAIL or db > ON_TRAIL:
            return None
        with self.lock:
            dist, prev, heap = {a: 0.0}, {}, [(0.0, a)]
            while heap:
                d, u = heapq.heappop(heap)
                if u == b:
                    break
                if d > dist.get(u, math.inf):
                    continue
                for v in self.edges[u]:
                    nd = d + math.dist(self.pts[u], self.pts[v])
                    if nd < dist.get(v, math.inf):
                        dist[v], prev[v] = nd, u
                        heapq.heappush(heap, (nd, v))
            if b not in dist:
                return None
            path, k = [b], b
            while k != a:
                k = prev[k]
                path.append(k)
            pts = [self.pts[k] for k in reversed(path)]
        pts = simplify([start] + pts + [goal], SIMPLIFY)[1:]
        return pts

    def to_json(self) -> dict:
        with self.lock:
            return {"points": [(round(x, 2), round(y, 2)) for x, y in self.pts]}


def simplify(pts: list[tuple[float, float]], eps: float) -> list[tuple[float, float]]:
    """Douglas-Peucker: keep the points where the line bends by more than eps."""
    if len(pts) < 3:
        return list(pts)
    (x0, y0), (x1, y1) = pts[0], pts[-1]
    L = math.hypot(x1 - x0, y1 - y0)

    def off(p):
        if L < 1e-9:
            return math.hypot(p[0] - x0, p[1] - y0)
        return abs((x1 - x0) * (y0 - p[1]) - (x0 - p[0]) * (y1 - y0)) / L

    k = max(range(1, len(pts) - 1), key=lambda i: off(pts[i]))
    if off(pts[k]) <= eps:
        return [pts[0], pts[-1]]
    return simplify(pts[:k + 1], eps)[:-1] + simplify(pts[k:], eps)
