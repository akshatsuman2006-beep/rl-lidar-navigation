"""Quick checks of the simulator, state, reward and ROS copies.

    python -m pytest tests -q        (or)        python tests/test_env.py
"""

import filecmp
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gymnasium.utils.env_checker import check_env  # noqa: E402

from nav_rl import config as C  # noqa: E402
from nav_rl.env import NavEnv  # noqa: E402
from nav_rl.geometry import box_segments, point_segments_distance, ray_cast, wall  # noqa: E402
from nav_rl.observation import action_to_command, lidar_sectors  # noqa: E402
from nav_rl.worlds import World, make_eval_worlds  # noqa: E402

ROS_PKG = os.path.join(ROOT, "ros2_ws", "src", "rl_agent", "rl_agent")


def test_ray_cast_square_room():
    segs = np.concatenate([wall(0, 0, 4, 0), wall(4, 0, 4, 4), wall(4, 4, 0, 4), wall(0, 4, 0, 0)])
    d = ray_cast((1.0, 2.0), np.array([0.0, math.pi / 2, math.pi, -math.pi / 2, math.pi / 4]), segs)
    assert np.allclose(d, [3.0, 2.0, 1.0, 2.0, 2.0 * math.sqrt(2)])


def test_ray_cast_box_and_range():
    segs = box_segments(2.0, 0.0, 1.0, 1.0)
    d = ray_cast((0.0, 0.0), np.array([0.0, math.pi]), segs, max_range=12.0)
    assert math.isclose(d[0], 1.5) and np.isinf(d[1])


def test_point_distance():
    assert math.isclose(point_segments_distance((1, 1), wall(0, 0, 4, 0)), 1.0)
    assert math.isclose(point_segments_distance((-3, 4), wall(0, 0, 4, 0)), 5.0)


def test_sectors():
    ang = np.arange(360) * C.DEG
    r = np.full(360, 5.0)
    r[0] = 1.0          # straight ahead -> sector 0
    r[90] = 0.7         # left -> sector 6
    r[187] = 0.05       # below range_min -> missing -> 3.5
    r[200] = np.inf     # missing
    s = lidar_sectors(r, ang)
    assert s.shape == (24,)
    assert math.isclose(s[0], 1.0 / 3.5) and math.isclose(s[6], 0.7 / 3.5)
    assert math.isclose(s[12], 1.0) and s.max() <= 1.0 and s.min() >= 0.0
    # beam at 352.5 deg belongs to sector 0 (centred on the front), 7.5 deg to sector 1
    r2 = np.full(360, 5.0)
    r2[353] = 1.0
    assert math.isclose(lidar_sectors(r2, ang)[0], 1.0 / 3.5)


def test_action_mapping():
    assert action_to_command([-1, 0]) == (0.0, 0.0)
    assert np.allclose(action_to_command([1, 1]), (0.3, 1.5))
    assert np.allclose(action_to_command([0, -1]), (0.15, -1.5))


def test_gym_api():
    env = NavEnv(level=3)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (28,) and env.observation_space.contains(obs)


def _corridor_env():
    segs = np.concatenate([wall(0, 0, 10, 0), wall(10, 0, 10, 2), wall(10, 2, 0, 2), wall(0, 2, 0, 0)])
    w = World(0, segs, (0, 0, 10, 2), start=np.array([1.0, 1.0, 0.0]), goal=np.array([8.0, 1.0]))
    env = NavEnv(randomize=False, worlds=[w])
    env.reset(seed=0)
    return env


def test_kinematics_and_progress_reward():
    env = _corridor_env()
    obs, r, term, trunc, _ = env.step(np.array([1.0, 0.0]))       # 0.3 m/s for 0.2 s
    assert math.isclose(env.x, 1.06, abs_tol=1e-9) and math.isclose(env.y, 1.0)
    # +10 * 0.06 progress - 0.05 time; walls are 1 m away -> no closeness penalty
    assert math.isclose(r, 10 * 0.06 - 0.05, abs_tol=1e-6)
    assert np.isclose(obs[26], 1.0) and np.isclose(obs[27], 0.0)
    # in place turn: v = 0, w = 1.5 -> 0.3 rad per step, jerk penalty 0.1 * 1.5
    _, r, *_ = env.step(np.array([-1.0, 1.0]))
    assert math.isclose(env.theta, 0.3, abs_tol=1e-9)
    assert math.isclose(r, -0.05 - 0.1 * 1.5, abs_tol=1e-6)


def test_goal_and_crash():
    env = _corridor_env()
    total, done, info = 0.0, False, {}
    while not done:
        _, r, term, trunc, info = env.step(np.array([1.0, 0.0]))
        total += r
        done = term or trunc
    assert info["is_success"] and not info["crashed"]
    assert math.isclose(info["path_length"], 6.84, abs_tol=0.07)

    env = _corridor_env()
    env.reset(seed=0)
    env.theta = math.pi / 2           # drive straight into the side wall, 1 m away
    done = False
    while not done:
        _, r, term, trunc, info = env.step(np.array([1.0, 0.0]))
        done = term or trunc
    assert info["crashed"] and r < -90
    assert env.y < 2.0 - C.ROBOT_RADIUS + 1e-9 + 0.3 * C.SUB_DT


def test_eval_maps_fixed():
    a, b = make_eval_worlds(), make_eval_worlds()
    assert len(a) == 20
    assert [w.level for w in a] == [0] * 4 + [1] * 6 + [2] * 6 + [3] * 4
    for wa, wb in zip(a, b):
        assert np.array_equal(wa.static_segs, wb.static_segs) and np.array_equal(wa.goal, wb.goal)


def test_gazebo_profile():
    """Larger Gazebo robot: bigger crash circle, wider track, closeness at r + 0.15."""
    prof = C.ROBOT_PROFILES["gazebo"]
    env = NavEnv(level=3, robot="gazebo")
    check_env(env, skip_render_check=True)
    assert env.radius == prof["radius"] and env.track == prof["wheel_track"]
    assert math.isclose(env.close_dist, prof["radius"] + 0.15)
    for w in make_eval_worlds(radius=prof["radius"]):
        assert point_segments_distance(w.start[:2], w.static_segs) >= prof["radius"] + 0.25
    # crash happens at 0.39 m from the wall instead of 0.2 m
    segs = np.concatenate([wall(0, 0, 10, 0), wall(10, 0, 10, 2), wall(10, 2, 0, 2), wall(0, 2, 0, 0)])
    w = World(0, segs, (0, 0, 10, 2), start=np.array([1.0, 1.0, math.pi / 2]), goal=np.array([8.0, 1.0]))
    env = NavEnv(randomize=False, worlds=[w], robot="gazebo")
    env.reset(seed=0)
    done = False
    while not done:
        _, _, term, trunc, info = env.step(np.array([1.0, 0.0]))
        done = term or trunc
    assert info["crashed"] and env.y > 2.0 - prof["radius"] - 0.3 * C.SUB_DT - 1e-9


def test_ros_copies_identical():
    for name in ("observation.py", "numpy_policy.py"):
        assert filecmp.cmp(os.path.join(ROOT, "nav_rl", name), os.path.join(ROS_PKG, name), shallow=False), \
            f"{name} differs between nav_rl/ and the ROS package"


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
