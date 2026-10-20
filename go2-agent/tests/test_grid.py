"""The obstacle grid and A* on their own, with made-up LiDAR points."""
import math

import numpy as np

from go2agent.nav.grid import MEMORY_S, R_LOW, R_TALL, ObstacleGrid

HALL = {"x": [-2.0, 2.5], "y": [-1.2, 1.0]}


def blob(x, y, h, half=0.08):
    """Points of a small object at (x, y), `h` high, as the robot at the origin sees it."""
    g = np.arange(-half, half + 1e-6, 0.03)
    return np.array([[x + dx, y + dy, h] for dx in g for dy in g], dtype=np.float32)


def grid_with(world, *objs, t=100.0):
    g = ObstacleGrid(world)
    g.integrate(np.vstack(objs), 0.0, 0.0, 0.0, t=t)
    return g


def clearance_along(world, g, pts, start, now=100.0):
    """Smallest distance from the planned polyline to any marked cell."""
    tall, low = g.occupied(now)
    cells = [g.centre(i, j) for i, j in zip(*np.nonzero(tall | low))]
    line = [start] + pts
    best = math.inf
    for (x0, y0), (x1, y1) in zip(line, line[1:]):
        for t in np.linspace(0, 1, 50):
            x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
            best = min(best, min(math.hypot(x - cx, y - cy) for cx, cy in cells))
    return best


def test_free_room_is_one_straight_leg(world):
    g = ObstacleGrid(world)
    assert g.plan((-1.5, 0.0), (1.8, 0.0), HALL, now=100.0) == [(1.8, 0.0)]


def test_walks_around_a_box(world):
    g = grid_with(world, blob(0.0, 0.0, 0.40))
    pts = g.plan((-1.5, 0.0), (1.5, 0.0), HALL, now=100.0)
    assert pts is not None and len(pts) >= 2 and pts[-1] == (1.5, 0.0)
    assert clearance_along(world, g, pts, (-1.5, 0.0)) >= R_TALL - 0.05


def test_low_things_need_less_room(world):
    tall = grid_with(world, blob(0.0, 0.0, 0.40))
    low = grid_with(world, blob(0.0, 0.0, 0.08))
    detour = lambda g: max(abs(y) for _, y in g.plan((-1.5, 0.0), (1.5, 0.0), HALL, now=100.0))
    assert detour(low) < detour(tall)
    assert clearance_along(world, low, low.plan((-1.5, 0.0), (1.5, 0.0), HALL, now=100.0),
                           (-1.5, 0.0)) >= R_LOW - 0.05


def test_no_way_through_a_blocked_passage(world):
    wall = np.vstack([blob(0.0, y, 0.4) for y in np.arange(-1.2, 1.01, 0.1)])
    g = grid_with(world, wall)
    assert g.plan((-1.5, 0.0), (1.5, 0.0), HALL, now=100.0) is None


def test_obstacles_are_forgotten_after_a_while(world):
    g = grid_with(world, blob(0.0, 0.0, 0.40), t=100.0)
    assert len(g.plan((-1.5, 0.0), (1.5, 0.0), HALL, now=100.0 + MEMORY_S - 0.5)) >= 2
    assert g.plan((-1.5, 0.0), (1.5, 0.0), HALL, now=100.0 + MEMORY_S + 0.5) == [(1.5, 0.0)]


def test_points_are_placed_with_the_pose(world):
    g = ObstacleGrid(world)
    g.integrate(blob(1.0, 0.0, 0.4, half=0.0), 2.0, 0.5, 90.0, t=100.0)    # 1 m ahead, facing +y
    tall, _ = g.occupied(100.0)
    (i, j), = zip(*np.nonzero(tall))
    x, y = g.centre(i, j)
    assert abs(x - 2.0) < 0.05 and abs(y - 1.5) < 0.05


def test_goal_next_to_furniture_is_still_reached(world):
    g = grid_with(world, blob(0.0, 0.6, 0.40))                  # a cabinet the place faces
    pts = g.plan((-1.5, 0.0), (0.0, 0.2), HALL, now=100.0)
    assert pts is not None
    assert math.hypot(pts[-1][0] - 0.0, pts[-1][1] - 0.2) <= 0.3
