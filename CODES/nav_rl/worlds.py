"""Random training worlds, curriculum levels and the 20 fixed test maps.

Curriculum levels (Section 5.8: "open space, to objects, then tight spaces and
lastly dynamic objects"):
    0 open     empty walled room
    1 objects  room with 3-8 boxes of random size and rotation
    2 tight    room split by internal walls with narrow doorways, plus clutter
               and box pairs that leave robot-sized gaps
    3 dynamic  a level 1 or 2 layout with 1-3 boxes moving back and forth

Every world is checked to make sure the goal can be reached by the robot
(grid flood fill with obstacles grown by the robot radius), ignoring the
moving boxes. Doorways, squeeze gaps and room sizes scale with the robot
radius, so the same levels work for the 0.2 m report robot and the larger
Gazebo model; for r = 0.2 m the numbers are the ones written below.
"""

from dataclasses import dataclass, field

import numpy as np

from .config import ROBOT_RADIUS, N_EVAL_MAPS
from .geometry import box_segments, point_segments_distance, points_segments_distance, wall

def _scale(radius):
    """Room size multiplier: 1.0 for the 0.2 m robot, larger for bigger robots."""
    return max(1.0, 0.5 + radius / 0.4)


@dataclass
class MovingBox:
    """A box that walks back and forth between p0 and p1 (a "person")."""
    w: float
    h: float
    angle: float
    p0: np.ndarray
    p1: np.ndarray
    speed: float
    phase: float  # 0..1, where on its round trip it starts

    def center(self, t):
        length = float(np.linalg.norm(self.p1 - self.p0))
        if length < 1e-9 or self.speed <= 0:
            return self.p0.copy()
        period = 2.0 * length / self.speed
        d = ((self.phase * period + t) % period) * self.speed
        if d > length:
            d = 2.0 * length - d
        return self.p0 + (self.p1 - self.p0) * (d / length)

    def segments(self, t):
        c = self.center(t)
        return box_segments(c[0], c[1], self.w, self.h, self.angle)


@dataclass
class World:
    level: int
    static_segs: np.ndarray                  # (M, 2, 2)
    bounds: tuple                            # (xmin, ymin, xmax, ymax)
    start: np.ndarray = None                 # (x, y, theta)
    goal: np.ndarray = None                  # (x, y)
    movers: list = field(default_factory=list)

    def segments(self, t=0.0):
        if not self.movers:
            return self.static_segs
        return np.concatenate([self.static_segs] + [m.segments(t) for m in self.movers], axis=0)


# --------------------------------------------------------------------- layouts
def _room(W, H):
    return [wall(0, 0, W, 0), wall(W, 0, W, H), wall(W, H, 0, H), wall(0, H, 0, 0)]


def _random_box(rng, W, H, size_lo=0.2, size_hi=0.9, margin=0.3):
    w, h = rng.uniform(size_lo, size_hi, size=2)
    cx = rng.uniform(margin, W - margin)
    cy = rng.uniform(margin, H - margin)
    ang = 0.0 if rng.random() < 0.5 else rng.uniform(0, np.pi)
    return box_segments(cx, cy, w, h, ang), np.array([cx, cy]), 0.5 * np.hypot(w, h)


def _box_ok(segs, center, half_diag, keep_clear, clear=0.5):
    """True if a box stays at least `clear` m away from every point in keep_clear."""
    for p in keep_clear:
        if np.linalg.norm(center - p) < half_diag + clear:
            return False
        if point_segments_distance(p, segs) < clear:
            return False
    return True


def _layout_open(rng, radius):
    k = _scale(radius)
    W, H = k * rng.uniform(4.0, 8.0), k * rng.uniform(3.5, 7.0)
    return _room(W, H), (W, H)


def _layout_objects(rng, radius):
    k = _scale(radius)
    W, H = k * rng.uniform(5.0, 9.0), k * rng.uniform(4.0, 8.0)
    segs = _room(W, H)
    for _ in range(rng.integers(3, 9)):
        segs.append(_random_box(rng, W, H)[0])
    return segs, (W, H)


def _divider(rng, W, H, vertical, lo, hi, door_w):
    """Wall across the room at a random position in [lo, hi] with one doorway."""
    span = H if vertical else W
    pos = rng.uniform(lo, hi)
    d0 = rng.uniform(0.4, span - 0.4 - door_w)
    d1 = d0 + door_w
    if vertical:
        parts = [wall(pos, 0, pos, d0), wall(pos, d1, pos, H)]
        door = np.array([pos, 0.5 * (d0 + d1)])
    else:
        parts = [wall(0, pos, d0, pos), wall(d1, pos, W, pos)]
        door = np.array([0.5 * (d0 + d1), pos])
    return parts, door


def _layout_tight(rng, radius):
    k = _scale(radius)
    W, H = k * rng.uniform(6.0, 9.0), k * rng.uniform(4.5, 8.0)
    clear = radius + 0.3                       # 0.5 m kept free around doorways
    segs = _room(W, H)
    doors = []
    n_div = rng.integers(1, 3)
    if n_div == 1:
        vertical = rng.random() < 0.5
        span = W if vertical else H
        parts, door = _divider(rng, W, H, vertical, 0.35 * span, 0.65 * span,
                              2 * radius + rng.uniform(0.2, 0.5))   # 0.6-0.9 m
        segs += parts
        doors.append(door)
    else:
        # two parallel dividers -> three rooms in a row, each with a door
        vertical = W >= H
        span = W if vertical else H
        for lo, hi in ((0.25, 0.4), (0.6, 0.75)):
            parts, door = _divider(rng, W, H, vertical, lo * span, hi * span,
                                  2 * radius + rng.uniform(0.2, 0.5))
            segs += parts
            doors.append(door)
    # clutter, kept away from the doorways
    placed = 0
    for _ in range(60):
        if placed >= rng.integers(4, 9):
            break
        b, c, hd = _random_box(rng, W, H, 0.2, 0.7)
        if _box_ok(b, c, hd, doors, clear):
            segs.append(b)
            placed += 1
    # one or two "squeeze" gaps: two boxes leaving a 0.55-0.8 m passage
    for _ in range(rng.integers(1, 3)):
        gap = 2 * radius + rng.uniform(0.15, 0.4)
        bw, bh = rng.uniform(0.3, 0.8), rng.uniform(0.3, 0.6)
        cx, cy = rng.uniform(1.0, W - 1.0), rng.uniform(1.0, H - 1.0)
        ang = rng.uniform(0, np.pi)
        off = np.array([np.cos(ang), np.sin(ang)]) * (0.5 * gap + 0.5 * bw)
        for sgn in (-1, 1):
            c = np.array([cx, cy]) + sgn * off
            b = box_segments(c[0], c[1], bw, bh, ang)
            if _box_ok(b, c, 0.5 * np.hypot(bw, bh), doors, clear):
                segs.append(b)
    return segs, (W, H)


def _add_movers(rng, world, n):
    W, H = world.bounds[2], world.bounds[3]
    for _ in range(n):
        for _ in range(40):
            w, h = rng.uniform(0.25, 0.45, size=2)
            hd = 0.5 * np.hypot(w, h)
            p0 = rng.uniform([0.5, 0.5], [W - 0.5, H - 0.5])
            ang = rng.uniform(0, 2 * np.pi)
            length = rng.uniform(1.0, 3.0)
            p1 = p0 + length * np.array([np.cos(ang), np.sin(ang)])
            line = p0 + np.linspace(0, 1, 25)[:, None] * (p1 - p0)
            if np.min(points_segments_distance(line, world.static_segs)) < hd + 0.08:
                continue
            world.movers.append(MovingBox(w, h, rng.uniform(0, np.pi), p0, p1,
                                          rng.uniform(0.1, 0.35), rng.random()))
            break


# --------------------------------------------------------------- start / goal
def _reachable(segs, bounds, start, goal, inflate, res=0.1):
    xmin, ymin, xmax, ymax = bounds
    xs = np.arange(xmin + 0.5 * res, xmax, res)
    ys = np.arange(ymin + 0.5 * res, ymax, res)
    X, Y = np.meshgrid(xs, ys)
    d = points_segments_distance(np.stack([X.ravel(), Y.ravel()], 1), segs)
    free = (d > inflate).reshape(X.shape)

    def cell(p):
        return (min(max(int((p[1] - ymin) / res), 0), len(ys) - 1),
                min(max(int((p[0] - xmin) / res), 0), len(xs) - 1))

    s, g = cell(start), cell(goal)
    if not (free[s] and free[g]):
        return False
    reached = np.zeros_like(free)
    reached[s] = True
    while True:
        new = reached.copy()
        new[1:, :] |= reached[:-1, :]
        new[:-1, :] |= reached[1:, :]
        new[:, 1:] |= reached[:, :-1]
        new[:, :-1] |= reached[:, 1:]
        new[1:, 1:] |= reached[:-1, :-1]
        new[:-1, :-1] |= reached[1:, 1:]
        new[1:, :-1] |= reached[:-1, 1:]
        new[:-1, 1:] |= reached[1:, :-1]
        new &= free
        if new[g]:
            return True
        if np.array_equal(new, reached):
            return False
        reached = new


def _free_point(rng, world, clearance, mover_clearance):
    W, H = world.bounds[2], world.bounds[3]
    for _ in range(200):
        p = rng.uniform([clearance, clearance], [W - clearance, H - clearance])
        if point_segments_distance(p, world.static_segs) < clearance:
            continue
        if any(point_segments_distance(p, np.array([[m.p0, m.p1]])) < mover_clearance
               for m in world.movers):
            continue
        return p
    return None


def _place_start_goal(rng, world, min_dist, max_dist, radius):
    clearance = radius + 0.25                  # 0.45 m free around start and goal
    for _ in range(30):
        s = _free_point(rng, world, clearance, radius + 0.7)
        g = _free_point(rng, world, clearance, radius + 0.3)
        if s is None or g is None:
            continue
        dist = np.linalg.norm(g - s)
        if not (min_dist <= dist <= max_dist):
            continue
        if not _reachable(world.static_segs, world.bounds, s, g, radius + 0.01):
            continue
        world.start = np.array([s[0], s[1], rng.uniform(-np.pi, np.pi)])
        world.goal = g
        return True
    return False


def generate_world(level, rng, radius=ROBOT_RADIUS):
    """Random world for curriculum level 0..3, with start and goal placed."""
    for _ in range(100):
        if level == 0:
            segs, (W, H) = _layout_open(rng, radius)
        elif level == 1:
            segs, (W, H) = _layout_objects(rng, radius)
        elif level == 2:
            segs, (W, H) = _layout_tight(rng, radius)
        else:
            segs, (W, H) = (_layout_objects if rng.random() < 0.5 else _layout_tight)(rng, radius)
        world = World(level, np.concatenate(segs, axis=0), (0.0, 0.0, W, H))
        if level == 3:
            _add_movers(rng, world, int(rng.integers(1, 4)))
        min_d, max_d = (1.0, 5.0) if level == 0 else (1.5, 9.0)
        if _place_start_goal(rng, world, min_d, max_d, radius):
            return world
    raise RuntimeError(f"could not generate a level {level} world")


# ------------------------------------------------------------ fixed test maps
EVAL_SEED = 20261208


def eval_levels(n=N_EVAL_MAPS):
    """Spread the test maps over the levels: 20 -> 4 open, 6 objects, 6 tight, 4 dynamic."""
    weights = np.array([0.2, 0.3, 0.3, 0.2])
    counts = np.floor(weights * n).astype(int)
    counts[np.argsort(-(weights * n - counts))[: n - counts.sum()]] += 1
    return [lvl for lvl, c in enumerate(counts) for _ in range(c)]


def make_eval_worlds(n=N_EVAL_MAPS, seed=EVAL_SEED, radius=ROBOT_RADIUS):
    """The fixed test maps. Same seed -> same maps, every time, on every machine.

    The seeds are far away from anything the training environment draws, so
    these maps are never seen during training.
    """
    return [generate_world(lvl, np.random.default_rng([seed, i]), radius)
            for i, lvl in enumerate(eval_levels(n))]
