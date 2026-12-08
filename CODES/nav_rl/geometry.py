"""Vectorised 2D geometry: LiDAR ray casting and robot-to-wall distances.

Walls and boxes are straight segments stored as an (M, 2, 2) array:
segs[j] = [[ax, ay], [bx, by]].
"""

import numpy as np


def ray_cast(origin, angles, segs, max_range=np.inf):
    """Distance along every beam to the first segment it hits (Section 5.7).

    For a beam p + t d and a wall a + u e (e = b - a):
        t = ((a - p) x e) / (d x e),   u = ((a - p) x d) / (d x e)
    A hit counts if t > 0 and 0 <= u <= 1; the smallest t per beam is kept.
    All beams are tested against all walls at once.

    origin: (2,) sensor position in the world frame
    angles: (N,) beam directions in the world frame (rad)
    segs:   (M, 2, 2)
    returns (N,) distances; inf where nothing is hit within max_range.
    """
    angles = np.asarray(angles, dtype=np.float64)
    if len(segs) == 0:
        return np.full(angles.shape, np.inf)
    dx, dy = np.cos(angles)[:, None], np.sin(angles)[:, None]   # (N, 1)
    a = segs[:, 0, :]
    e = segs[:, 1, :] - a                                       # (M, 2)
    ap = a - np.asarray(origin, dtype=np.float64)               # (M, 2)
    ex, ey = e[None, :, 0], e[None, :, 1]
    apx, apy = ap[None, :, 0], ap[None, :, 1]

    denom = dx * ey - dy * ex                                   # d x e      (N, M)
    t_num = apx * ey - apy * ex                                 # (a-p) x e  (1, M)
    u_num = apx * dy - apy * dx                                 # (a-p) x d  (N, M)
    parallel = np.abs(denom) < 1e-12
    safe = np.where(parallel, 1.0, denom)
    t = t_num / safe
    u = u_num / safe
    hit = (~parallel) & (t > 1e-9) & (u >= 0.0) & (u <= 1.0)
    t = np.where(hit, t, np.inf).min(axis=1)
    t[t > max_range] = np.inf
    return t


def point_segments_distance(p, segs):
    """Shortest distance from point p (2,) to any of the segments (M, 2, 2)."""
    if len(segs) == 0:
        return np.inf
    a = segs[:, 0, :]
    e = segs[:, 1, :] - a
    ap = np.asarray(p, dtype=np.float64) - a
    ee = np.einsum("ij,ij->i", e, e)
    u = np.clip(np.einsum("ij,ij->i", ap, e) / np.maximum(ee, 1e-12), 0.0, 1.0)
    diff = ap - u[:, None] * e
    return float(np.sqrt(np.min(np.einsum("ij,ij->i", diff, diff))))


def points_segments_distance(pts, segs):
    """Distance from each of K points (K, 2) to the nearest segment -> (K,)."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(segs) == 0:
        return np.full(len(pts), np.inf)
    a = segs[None, :, 0, :]                     # (1, M, 2)
    e = segs[None, :, 1, :] - a                 # (1, M, 2)
    ap = pts[:, None, :] - a                    # (K, M, 2)
    ee = np.maximum((e * e).sum(-1), 1e-12)     # (1, M)
    u = np.clip((ap * e).sum(-1) / ee, 0.0, 1.0)
    diff = ap - u[..., None] * e
    return np.sqrt((diff * diff).sum(-1).min(axis=1))


def box_segments(cx, cy, w, h, angle=0.0):
    """Four segments of a w x h rectangle centred at (cx, cy), rotated by angle."""
    c, s = np.cos(angle), np.sin(angle)
    hw, hh = 0.5 * w, 0.5 * h
    local = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
    rot = np.array([[c, -s], [s, c]])
    corners = local @ rot.T + np.array([cx, cy])
    return np.stack([corners, np.roll(corners, -1, axis=0)], axis=1)   # (4, 2, 2)


def wall(x0, y0, x1, y1):
    return np.array([[[x0, y0], [x1, y1]]], dtype=np.float64)
