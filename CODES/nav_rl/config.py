"""Constants taken from the End-Semester report (Chapters 4 and 5).

Everything that the simulator, the training script, the evaluation script and
the ROS 2 node must agree on lives here, so a value is changed in one place.
"""

import math

# ---------------------------------------------------------------- robot (Ch. 4)
ROBOT_RADIUS = 0.20            # m, collision circle around the 280 x 282 mm body (5.7)
WHEEL_TRACK = 0.244            # m, side-to-side wheel gap L (Table 4.1, 4.4)

# Robots the simulator can train for. "report" is the version 6 robot of the
# report. "gazebo" is the current URDF in ros2_ws_2/src/my_robot_description
# (0.6 x 0.4 m body, wheels at x +-0.2, y +-0.225 -> 0.6 x 0.5 m overall,
# circumscribed circle 0.39 m; diff-drive wheel_separation 0.45 m).
# front_offset = base_link to the front of the body (used by the safety stop).
ROBOT_PROFILES = {
    "report": dict(radius=0.20, wheel_track=0.244, front_offset=0.14),
    "gazebo": dict(radius=0.39, wheel_track=0.45, front_offset=0.30),
}
DEFAULT_ROBOT = "report"
CLEARANCE_MARGIN = 0.15        # "too close" starts this far from the body: 0.2 + 0.15 = 0.35 m (Table 5.1)

# ---------------------------------------------------------------- LiDAR (4.5, 5.7)
N_BEAMS = 360                  # one reading per degree
LIDAR_RANGE_MIN = 0.15         # m, closer readings are "not available"
LIDAR_RANGE_MAX = 12.0         # m, further readings are "not available"
LIDAR_NOISE_STD = 0.01         # m, nominal noise (Section 6.5: "1 cm of noise")

# ---------------------------------------------------------------- state (5.3)
N_SECTORS = 24                 # 360 beams -> 24 slices of 15 degrees
SECTOR_CAP = 3.5               # m, readings capped at 3.5 m and divided by 3.5
MAX_GOAL_DIST = 10.0           # m, goal distance is divided by this and clipped to 1
OBS_DIM = N_SECTORS + 2 + 2    # 24 sectors + goal distance + goal angle + last action = 28

# ---------------------------------------------------------------- action (5.3)
V_SCALE = 0.15                 # v = 0.15 (a1 + 1)  -> 0 .. 0.3 m/s
W_SCALE = 1.5                  # w = 1.5 a2         -> -1.5 .. 1.5 rad/s
V_MAX = 2.0 * V_SCALE
W_MAX = W_SCALE

# ---------------------------------------------------------------- timing (5.3)
STEP_DT = 0.2                  # s, one decision every 0.2 s
N_SUBSTEPS = 4                 # each step split into 4 substeps ...
SUB_DT = STEP_DT / N_SUBSTEPS  # ... of 0.05 s
MAX_EPISODE_STEPS = 400        # 80 s run length limit (Table 5.2)

# ---------------------------------------------------------------- reward (Table 5.1)
K_PROGRESS = 10.0              # + kp * distance gained (m)
STEP_PENALTY = 0.05            # - 0.05 every step
K_CLOSE = 2.0                  # - kc * max(0, 0.35 - d_min)
CLOSE_DIST = 0.35              # m (report robot; the env uses radius + CLEARANCE_MARGIN)
K_SMOOTH = 0.1                 # - ks * |w_t - w_(t-1)|
GOAL_TOLERANCE = 0.20          # m, reaching the goal
R_GOAL = 100.0
R_CRASH = -100.0

# ---------------------------------------------------------------- SAC (Table 5.2)
SAC_HPARAMS = dict(
    learning_rate=3e-4,
    gamma=0.99,
    buffer_size=1_000_000,
    batch_size=256,
    tau=0.005,
    ent_coef="auto",
    target_entropy=-2.0,
    learning_starts=10_000,
    train_freq=1,
    gradient_steps=1,
)
NET_ARCH = [256, 256]          # actor and both critics, ReLU
TOTAL_TIMESTEPS = 500_000
EVAL_FREQ = 10_000
N_EVAL_MAPS = 20

# ---------------------------------------------------------------- curriculum (5.8)
LEVEL_NAMES = ("open", "objects", "tight", "dynamic")
N_LEVELS = len(LEVEL_NAMES)

DEG = math.pi / 180.0
