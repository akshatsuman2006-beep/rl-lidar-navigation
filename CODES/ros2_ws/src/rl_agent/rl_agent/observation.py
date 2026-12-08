"""Builds the 28-value state of Section 5.3.

This file has no dependencies beyond NumPy so it can be shared verbatim with
the ROS 2 node (ros2_ws/src/rl_agent/rl_agent/observation.py is an identical
copy; tests/test_env.py checks that the two never drift apart).

State layout (all roughly in [-1, 1]):
    [0:24]  closest reading in each 15 degree slice, capped at 3.5 m, / 3.5
    [24]    distance to the goal / max_goal_dist, clipped to [0, 1]
    [25]    angle of the goal from the robot heading, wrapped to [-pi, pi], / pi
    [26]    last forward speed, scaled to [-1, 1]   (v / 0.15 - 1)
    [27]    last turning speed, scaled to [-1, 1]   (w / 1.5)

Sector k is centred on the angle k * 15 degrees in the robot frame
(counter-clockwise, 0 = straight ahead), so sector 0 looks forward,
sector 6 to the left, sector 12 behind and sector 18 to the right.
"""

import math

import numpy as np

N_SECTORS = 24
SECTOR_CAP = 3.5
RANGE_MIN = 0.15
RANGE_MAX = 12.0
MAX_GOAL_DIST = 10.0
V_SCALE = 0.15
W_SCALE = 1.5


def wrap_angle(a):
    """Wrap an angle (or array of angles) to [-pi, pi)."""
    return (np.asarray(a) + math.pi) % (2.0 * math.pi) - math.pi


def lidar_sectors(ranges, angles, n_sectors=N_SECTORS, cap=SECTOR_CAP,
                  range_min=RANGE_MIN, range_max=RANGE_MAX):
    """Minimum reading per angular sector, normalised to [0, 1].

    ranges: beam distances (m). NaN, inf, and values outside
            [range_min, range_max] are "missing" and count as `cap`.
    angles: beam angles in the robot frame (rad), same length as ranges.
    """
    r = np.asarray(ranges, dtype=np.float64)
    ang = np.asarray(angles, dtype=np.float64)
    valid = np.isfinite(r) & (r >= range_min) & (r <= range_max)
    r = np.where(valid, np.minimum(r, cap), cap)
    width = 2.0 * math.pi / n_sectors
    idx = np.floor(np.mod(ang + 0.5 * width, 2.0 * math.pi) / width).astype(np.int64) % n_sectors
    out = np.full(n_sectors, cap, dtype=np.float64)
    np.minimum.at(out, idx, r)
    return out / cap


def action_to_command(action):
    """Network output (a1, a2) in [-1, 1]^2 -> (v [m/s], w [rad/s])."""
    a1 = float(np.clip(action[0], -1.0, 1.0))
    a2 = float(np.clip(action[1], -1.0, 1.0))
    return V_SCALE * (a1 + 1.0), W_SCALE * a2


def command_to_action(v, w):
    """(v, w) -> scaled values in [-1, 1] (inverse of action_to_command)."""
    return (float(np.clip(v / V_SCALE - 1.0, -1.0, 1.0)),
            float(np.clip(w / W_SCALE, -1.0, 1.0)))


def build_observation(ranges, angles, goal_dist, goal_angle, last_v, last_w,
                      max_goal_dist=MAX_GOAL_DIST):
    """Assemble the 28-value state.

    goal_dist:  distance from robot centre to goal (m)
    goal_angle: bearing of the goal in the robot frame (rad, CCW positive)
    last_v, last_w: command sent on the previous step (m/s, rad/s)
    """
    sectors = lidar_sectors(ranges, angles)
    la_v, la_w = command_to_action(last_v, last_w)
    obs = np.empty(N_SECTORS + 4, dtype=np.float32)
    obs[:N_SECTORS] = sectors
    obs[N_SECTORS] = min(max(goal_dist / max_goal_dist, 0.0), 1.0)
    obs[N_SECTORS + 1] = float(wrap_angle(goal_angle)) / math.pi
    obs[N_SECTORS + 2] = la_v
    obs[N_SECTORS + 3] = la_w
    return obs
