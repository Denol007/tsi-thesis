"""Routes between named places, through the doors.

The graph is built from the same map the agent sees (places and room
rectangles), so it works unchanged on the robot with a waypoints file
recorded on site:

- every `door_*` place gets an approach point on each side, APPROACH metres
  along its heading, so the robot always crosses a doorway straight through
  its middle instead of cutting the jamb;
- two points are joined when one room rectangle holds both (a rectangle is
  convex, so the straight line between them cannot meet that room's walls).

Furniture and things on the floor are not in the map. The LiDAR rules in L2
and the watchdog catch them on the way; a blocked segment ends the route with
"blocked" and the agent decides what to do. There is no local obstacle
avoidance -- that is out of the thesis' scope.
"""
import heapq
import math
from dataclasses import dataclass

from ..world import World

DOOR_PREFIX = "door_"
APPROACH = 0.5          # m from a doorway's centre to its approach points
MERGE = 0.15            # a place this close to an approach point stands in for it
AT_NODE = 0.15          # the robot this close to a node starts from it


@dataclass(frozen=True)
class Node:
    name: str
    x: float
    y: float
    place: bool          # a named place the agent can ask for


class Graph:
    def __init__(self, world: World):
        self.world = world
        self.nodes: dict[str, Node] = {}
        self.edges: dict[str, set[str]] = {}
        places = list(world.places.values())
        for p in places:
            self._add(Node(p.name, p.x, p.y, True))
        for door in (p for p in places if p.name.startswith(DOOR_PREFIX)):
            ux, uy = math.cos(math.radians(door.yaw)), math.sin(math.radians(door.yaw))
            for sign in (1, -1):
                ax = round(door.x + sign * APPROACH * ux, 3)
                ay = round(door.y + sign * APPROACH * uy, 3)
                near = [p for p in places if not p.name.startswith(DOOR_PREFIX)
                        and math.hypot(p.x - ax, p.y - ay) < MERGE]
                if near:
                    side = near[0].name
                else:
                    side = f"{door.name}:{world.room_of(ax, ay)}"
                    self._add(Node(side, ax, ay, False))
                self._link(door.name, side)
        # Within a room: everything but the doorways themselves, which are only
        # reached from their approach points.
        inner = [n for n in self.nodes.values() if not n.name.startswith(DOOR_PREFIX) or ":" in n.name]
        for i, a in enumerate(inner):
            for b in inner[i + 1:]:
                if self._same_room(a.x, a.y, b.x, b.y):
                    self._link(a.name, b.name)

    def _add(self, n: Node) -> None:
        self.nodes[n.name] = n
        self.edges.setdefault(n.name, set())

    def _link(self, a: str, b: str) -> None:
        self.edges[a].add(b)
        self.edges[b].add(a)

    def _same_room(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        eps = 1e-6
        return any(r["x"][0] - eps <= min(x0, x1) and max(x0, x1) <= r["x"][1] + eps and
                   r["y"][0] - eps <= min(y0, y1) and max(y0, y1) <= r["y"][1] + eps
                   for r in self.world.rooms.values())

    def _dist(self, a: str, b: str) -> float:
        na, nb = self.nodes[a], self.nodes[b]
        return math.hypot(na.x - nb.x, na.y - nb.y)

    def route(self, x: float, y: float, goal: str) -> list[Node] | None:
        """Nodes to drive through from (x, y) to the place `goal`, goal last;
        [] when already there; None when no route exists."""
        if goal not in self.world.places:
            raise KeyError(goal)
        g = self.nodes[goal]
        if math.hypot(g.x - x, g.y - y) < AT_NODE:
            return []
        # The start joins the graph like any point: at a node, or seeing nodes in its room.
        starts = {n: math.hypot(self.nodes[n].x - x, self.nodes[n].y - y) for n in self.nodes
                  if math.hypot(self.nodes[n].x - x, self.nodes[n].y - y) < AT_NODE
                  or (":" in n or not n.startswith(DOOR_PREFIX))
                  and self._same_room(x, y, self.nodes[n].x, self.nodes[n].y)}
        dist = dict(starts)
        prev: dict[str, str | None] = {n: None for n in starts}
        heap = [(d, n) for n, d in starts.items()]
        heapq.heapify(heap)
        done = set()
        while heap:
            d, n = heapq.heappop(heap)
            if n in done:
                continue
            done.add(n)
            if n == goal:
                break
            for m in self.edges[n]:
                nd = d + self._dist(n, m)
                if nd < dist.get(m, math.inf):
                    dist[m], prev[m] = nd, n
                    heapq.heappush(heap, (nd, m))
        if goal not in done:
            return None
        path, n = [], goal
        while n is not None:
            path.append(self.nodes[n])
            n = prev[n]
        path.reverse()
        if math.hypot(path[0].x - x, path[0].y - y) < AT_NODE:
            path = path[1:]                    # already standing on the first node
        return path

    def to_json(self) -> dict:
        return {"nodes": [vars(n) for n in self.nodes.values()],
                "edges": sorted({tuple(sorted((a, b))) for a in self.edges for b in self.edges[a]})}
