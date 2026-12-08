"""Gymnasium environment: the 2D training simulator of Section 5.7.

One step = 0.2 s, simulated as four 0.05 s substeps of skid-steer motion with
a collision check (robot = 0.2 m circle, or the Gazebo model's 0.39 m with
robot="gazebo") after every substep. After the last
substep a 360-beam LiDAR scan is ray-cast against all wall/box segments.

Domain randomisation (Section 5.8), drawn fresh every episode when
`randomize=True`:
    * LiDAR noise (std 0.5-3 cm), random beam drop-outs (0-5 %, plus an
      occasional short arc of missing beams), small mounting yaw error
    * a new random world, start pose and goal each run
    * uneven movement: per-episode speed / turn-rate gains (wheel slip,
      battery voltage, skid-steer turning less than commanded), left/right
      imbalance and per-substep wheel-speed noise
"""

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import config as C
from .geometry import point_segments_distance, ray_cast
from .observation import action_to_command, build_observation, wrap_angle
from .worlds import generate_world

BEAM_ANGLES = np.arange(C.N_BEAMS) * (2.0 * math.pi / C.N_BEAMS)   # robot frame, CCW from front


class NavEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": int(1 / C.STEP_DT)}

    def __init__(self, level=0, randomize=True, worlds=None, revisit_prob=0.3,
                 robot=C.DEFAULT_ROBOT, render_mode=None):
        """
        level:        highest curriculum level unlocked (0..3)
        randomize:    apply domain randomisation; False = nominal robot and
                      sensor (1 cm LiDAR noise only), used for testing
        worlds:       optional fixed list of World objects (test maps). reset()
                      picks options["world_index"], or cycles through them.
        revisit_prob: chance an episode is drawn from an easier, already
                      passed level, so earlier skills are not forgotten
        robot:        key of config.ROBOT_PROFILES ("report" or "gazebo")
        """
        super().__init__()
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(C.OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.level = int(level)
        self.randomize = randomize
        self.fixed_worlds = worlds
        self.revisit_prob = revisit_prob
        self.render_mode = render_mode
        self.robot = robot
        prof = C.ROBOT_PROFILES[robot]
        self.radius = prof["radius"]
        self.track = prof["wheel_track"]
        self.close_dist = self.radius + C.CLEARANCE_MARGIN     # 0.35 m for the report robot
        self._next_fixed = 0
        self.world = None

    # ------------------------------------------------------------ curriculum
    def set_level(self, level):
        self.level = int(np.clip(level, 0, C.N_LEVELS - 1))

    def get_level(self):
        return self.level

    # ------------------------------------------------------------ randomisation
    def _sample_params(self):
        rng = self.np_random
        if not self.randomize:
            self.p = dict(noise=C.LIDAR_NOISE_STD, dropout=0.0, arc_drop=0.0, yaw_err=0.0,
                          v_gain=1.0, w_gain=1.0, lr_gain=(1.0, 1.0), wheel_noise=0.0)
            return
        self.p = dict(
            noise=rng.uniform(0.005, 0.03),
            dropout=rng.uniform(0.0, 0.05),
            arc_drop=rng.uniform(0.0, 0.1),          # chance per scan of a missing arc
            yaw_err=rng.uniform(-2.0, 2.0) * C.DEG,
            v_gain=rng.uniform(0.85, 1.10),
            w_gain=rng.uniform(0.75, 1.05),          # skid-steer turns less than commanded
            lr_gain=tuple(rng.uniform(0.95, 1.05, size=2)),
            wheel_noise=rng.uniform(0.0, 0.05),
        )

    # ------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if self.fixed_worlds is not None:
            i = options.get("world_index", self._next_fixed)
            self._next_fixed = (i + 1) % len(self.fixed_worlds)
            self.world = self.fixed_worlds[i]
        else:
            lvl = options.get("level")
            if lvl is None:
                lvl = self.level
                if lvl > 0 and self.np_random.random() < self.revisit_prob:
                    lvl = int(self.np_random.integers(0, lvl))
            self.world = generate_world(int(lvl), self.np_random, self.radius)

        self._sample_params()
        self.x, self.y, self.theta = map(float, self.world.start)
        self.t = 0.0
        self.steps = 0
        self.last_v, self.last_w = 0.0, 0.0
        self.prev_rho = self._goal_dist()
        self.start_dist = self.prev_rho
        self.path_length = 0.0
        self.sum_dw = 0.0
        self.min_clearance = np.inf
        self.ep_return = 0.0
        self.trajectory = [(self.x, self.y)]
        self._scan()
        return self._obs(), {"level": self.world.level}

    def step(self, action):
        v_cmd, w_cmd = action_to_command(action)
        crashed = self._move(v_cmd, w_cmd)
        self.steps += 1
        dmin = self._scan()
        rho = self._goal_dist()

        reward = (C.K_PROGRESS * (self.prev_rho - rho)
                  - C.STEP_PENALTY
                  - C.K_CLOSE * max(0.0, self.close_dist - dmin)
                  - C.K_SMOOTH * abs(w_cmd - self.last_w))
        self.sum_dw += abs(w_cmd - self.last_w)
        reached = rho < C.GOAL_TOLERANCE and not crashed
        if crashed:
            reward += C.R_CRASH
        elif reached:
            reward += C.R_GOAL
        terminated = crashed or reached
        truncated = (not terminated) and self.steps >= C.MAX_EPISODE_STEPS

        self.prev_rho = rho
        self.last_v, self.last_w = v_cmd, w_cmd
        self.ep_return += reward
        info = {"level": self.world.level}
        if terminated or truncated:
            info.update(
                is_success=bool(reached), crashed=bool(crashed), timeout=bool(truncated),
                time=self.steps * C.STEP_DT, path_length=self.path_length,
                start_dist=self.start_dist, smoothness=self.sum_dw / self.steps,
                min_clearance=self.min_clearance, ep_return=self.ep_return,
            )
        return self._obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------ simulation
    def _move(self, v, w):
        """Skid-steer kinematics (Section 4.4) over four 0.05 s substeps.
        Returns True on a crash."""
        p = self.p
        L = self.track
        vl_cmd, vr_cmd = v - w * L / 2.0, v + w * L / 2.0
        for _ in range(C.N_SUBSTEPS):
            vl, vr = vl_cmd * p["lr_gain"][0], vr_cmd * p["lr_gain"][1]
            if p["wheel_noise"] > 0:
                vl, vr = np.array([vl, vr]) * (1.0 + p["wheel_noise"] * self.np_random.standard_normal(2))
            v_act = p["v_gain"] * 0.5 * (vr + vl)
            w_act = p["w_gain"] * (vr - vl) / L
            th_mid = self.theta + 0.5 * w_act * C.SUB_DT
            dx, dy = v_act * math.cos(th_mid) * C.SUB_DT, v_act * math.sin(th_mid) * C.SUB_DT
            self.x += dx
            self.y += dy
            self.theta = float(wrap_angle(self.theta + w_act * C.SUB_DT))
            self.t += C.SUB_DT
            self.path_length += math.hypot(dx, dy)
            self.trajectory.append((self.x, self.y))
            d = point_segments_distance((self.x, self.y), self.world.segments(self.t))
            self.min_clearance = min(self.min_clearance, d - self.radius)
            if d < self.radius:
                return True
        return False

    def _scan(self):
        """Ray-cast the LiDAR. Stores the measured scan (noise, drop-outs,
        RPLIDAR range limits) for the state and returns the closest true
        reading, used by the 'too close' reward term."""
        p = self.p
        segs = self.world.segments(self.t)
        world_angles = self.theta + BEAM_ANGLES + p["yaw_err"]
        true = ray_cast((self.x, self.y), world_angles, segs, C.LIDAR_RANGE_MAX)
        meas = true + p["noise"] * self.np_random.standard_normal(C.N_BEAMS)
        if p["dropout"] > 0:
            meas[self.np_random.random(C.N_BEAMS) < p["dropout"]] = np.inf
        if p["arc_drop"] > 0 and self.np_random.random() < p["arc_drop"]:
            start = int(self.np_random.integers(C.N_BEAMS))
            idx = (start + np.arange(int(self.np_random.integers(3, 15)))) % C.N_BEAMS
            meas[idx] = np.inf
        meas[(meas < C.LIDAR_RANGE_MIN) | (meas > C.LIDAR_RANGE_MAX)] = np.inf
        self.ranges = meas
        return float(np.min(true))

    def _goal_dist(self):
        return math.hypot(self.world.goal[0] - self.x, self.world.goal[1] - self.y)

    def _obs(self):
        gx, gy = self.world.goal[0] - self.x, self.world.goal[1] - self.y
        goal_angle = math.atan2(gy, gx) - self.theta
        return build_observation(self.ranges, BEAM_ANGLES, math.hypot(gx, gy), goal_angle,
                                 self.last_v, self.last_w, C.MAX_GOAL_DIST)

    # ------------------------------------------------------------ rendering
    def render(self):
        if self.render_mode != "rgb_array":
            return None
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 5), dpi=80)
        draw_world(ax, self.world, self.t, np.array(self.trajectory), (self.x, self.y, self.theta),
                   self.ranges, radius=self.radius)
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        return img


def draw_world(ax, world, t=0.0, traj=None, pose=None, ranges=None, title=None, radius=C.ROBOT_RADIUS):
    """Draw walls, boxes, start, goal and (optionally) a path on a matplotlib axis."""
    import matplotlib.patches as mpatches
    for s in world.segments(t):
        ax.plot(s[:, 0], s[:, 1], "k-", lw=1.5)
    for m in world.movers:
        ax.plot([m.p0[0], m.p1[0]], [m.p0[1], m.p1[1]], ":", color="tab:orange", lw=1)
    sx, sy, _ = world.start
    ax.plot(sx, sy, "o", color="tab:blue", ms=6)
    ax.add_patch(mpatches.Circle(world.goal, C.GOAL_TOLERANCE, color="tab:green", alpha=0.4))
    if traj is not None and len(traj):
        ax.plot(traj[:, 0], traj[:, 1], "-", color="tab:red", lw=1.2)
    if pose is not None:
        x, y, th = pose
        if ranges is not None:
            ok = np.isfinite(ranges)
            ang = th + BEAM_ANGLES[ok]
            ax.scatter(x + ranges[ok] * np.cos(ang), y + ranges[ok] * np.sin(ang), s=1, c="tab:purple")
        ax.add_patch(mpatches.Circle((x, y), radius, fill=False, color="tab:red"))
        ax.plot([x, x + 0.3 * math.cos(th)], [y, y + 0.3 * math.sin(th)], "r-")
    b = world.bounds
    ax.set_xlim(b[0] - 0.2, b[2] + 0.2)
    ax.set_ylim(b[1] - 0.2, b[3] + 0.2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=8)
