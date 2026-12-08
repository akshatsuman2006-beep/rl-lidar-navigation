# Learned navigation controller: SAC in a 2D LiDAR simulator (Report Chapter 5)

```
CODES/
├── setup_venv.sh          creates ../.venv (Ubuntu 24.04 blocks system pip)
├── requirements.txt
├── train.py               SAC training (Table 5.2), curriculum, test every 10k steps
├── evaluate.py            test a model on the 20 fixed maps or new random maps
├── nav_rl/
│   ├── config.py          every number from the report in one place
│   ├── geometry.py        vectorised ray casting (Section 5.7) and wall distances
│   ├── worlds.py          random worlds, 4 curriculum levels, 20 fixed test maps
│   ├── env.py             Gymnasium env: skid-steer motion, LiDAR, reward, randomisation
│   ├── observation.py     28-value state (shared with the ROS node)
│   ├── numpy_policy.py    NumPy actor for the robot (shared with the ROS node)
│   ├── export.py          SB3 model -> .npz
│   └── evaluation.py      deterministic test runs and Table 6.3 measures
├── tests/test_env.py
└── ros2_ws/src/rl_agent/  ROS 2 Jazzy node: /scan + /goal_pose -> /cmd_vel
```

## 1. Set up the environment

```bash
cd CODES
./setup_venv.sh                 # once; creates ../.venv
source ../.venv/bin/activate
python -m pytest tests -q       # simulator, state, reward and kinematics checks
```

## 2. Train

```bash
python train.py                         # 500k steps, ~40 min on a laptop CPU (~210 steps/s)
python train.py --total-steps 50000     # quick check
tensorboard --logdir runs               # curves: eval/success_rate, curriculum/level, ...
```

Useful options: `--patience 15` stops after 15 tests (150k steps) without improvement;
`--no-curriculum` trains on the hardest level from the start; `--no-randomize` turns off
domain randomisation; `--n-envs 4` uses several simulators in parallel;
`--resume runs/X/best_model.zip` continues a run.

**Which robot?** `--robot report` (default) trains for the robot in the report: a 0.2 m collision
circle and a 0.244 m wheel track. Your current Gazebo URDF (`ros2_ws_2/src/my_robot_description`)
is much larger: a 0.6 × 0.4 m body, wheels at ±0.225 m, `wheel_separation` 0.45 m, about a 0.39 m
circle. A policy trained for 0.2 m will clip corners with that model. To test in that Gazebo
world, train for it:

```bash
python train.py --robot gazebo --run-name gazebo_v1
```

With the larger robot, doorways, squeeze gaps, room sizes and the "too close" distance
(radius + 0.15 m) all scale up. The robot is saved in the `.npz`, and `evaluate.py` and the ROS node
pick it up from there. Once the URDF is updated to the v6 sizes (Table 4.1), switch back to
`--robot report`.

Each run writes `runs/<name>/`: `best_model.zip` and `best_policy.npz` (the best score on the
test maps), `final_model.zip`, a checkpoint per test, `eval_log.csv` and TensorBoard logs.

## 3. Evaluate

```bash
python evaluate.py runs/<name>/best_model.zip --plot results/
python evaluate.py runs/<name>/best_policy.npz             # the exact actor the robot runs
python evaluate.py runs/<name>/best_model.zip --maps random --level 2 -n 100 --randomize
```

The report's target before moving to Gazebo is 90 % or more success on the 20 test maps.

## 4. Run on ROS 2 Jazzy (Gazebo or the robot)

The node only needs NumPy (no PyTorch), so it runs on the Pi 5 with the system Python.
Do **not** source the venv in ROS terminals.

```bash
cp runs/<name>/best_policy.npz ros2_ws/src/rl_agent/models/policy.npz
cd ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 launch rl_agent rl_agent.launch.py                       # robot
ros2 launch rl_agent rl_agent.launch.py use_sim_time:=true    # Gazebo
# or pick a policy file without copying it:
ros2 launch rl_agent rl_agent.launch.py policy_path:=$HOME/minor_project/CODES/runs/<name>/best_policy.npz
```

Set a goal with RViz's **2D Goal Pose** (publishes `/goal_pose`) or from the command line:

```bash
ros2 topic pub --once /goal_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: odom}, pose: {position: {x: 2.0, y: 1.0}}}"
ros2 service call /rl_agent/cancel std_srvs/srv/Trigger
```

The goal is moved into `base_link` with tf2 on every step, so `map` (SLAM Toolbox / AMCL) or
`odom` both work. The LiDAR mounting yaw is read from the `base_link -> <scan frame>` transform;
set `lidar_yaw_offset` if that transform is missing. Do not run Nav2's controller at the same
time, since both publish on `/cmd_vel`. Parameters are in `config/rl_agent.yaml`.
`speed_scale: 0.5` is a sensible limit for the first real-robot runs.

### With the Gazebo setup in `~/ros2_ws_2` (`my_robot_bringup_v2`)

That bringup already bridges `/scan` (frame `lidar_link`), `/cmd_vel` (Twist), `/tf` (`odom ->
base_footprint_link`) and `/clock`, so no changes are needed there:

```bash
# terminal 1
cd ~/ros2_ws_2 && source install/setup.bash
ros2 launch my_robot_bringup_v2 my_robot_gazebo.launch.xml
# terminal 2  (policy trained with --robot gazebo)
cd ~/minor_project/CODES/ros2_ws && source install/setup.bash
ros2 launch rl_agent rl_agent.launch.py use_sim_time:=true \
    policy_path:=$HOME/minor_project/CODES/runs/gazebo_v1/best_policy.npz
# terminal 3: in RViz set Fixed Frame = odom and use "2D Goal Pose", or:
ros2 topic pub --once /goal_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: odom}, pose: {position: {x: 3.0, y: 0.0}}}"
```

The Gazebo LiDAR sits 0.15 m in front of `base_link`. The node reads that from tf and moves every
reading to the robot centre, where the training simulator's LiDAR is. The safety stop uses the
body front from the policy file: 0.30 m for the Gazebo model, 0.14 m for the report robot.

## What the code implements (report → code)

| Report | Where |
|---|---|
| 360-beam ray-cast LiDAR, 0.15–12 m, 1 cm noise (5.7) | `geometry.ray_cast`, `NavEnv._scan` |
| Walls and boxes as segments; robot = 0.2 m circle; crash check after each substep (5.7) | `worlds.py`, `NavEnv._move` |
| Skid steer: vL,R = v ∓ ωL/2, L = 0.244 m (4.4) | `NavEnv._move` |
| 0.2 s step = 4 × 0.05 s substeps (5.3) | `config.STEP_DT`, `N_SUBSTEPS` |
| State: 24 × 15° sector minimums ÷ 3.5, goal distance, goal angle ÷ π, last action (5.3) | `observation.build_observation` |
| v = 0.15(a1+1), ω = 1.5·a2 (5.3) | `observation.action_to_command` |
| Reward, Table 5.1: +10·Δρ, −0.05, −2·max(0, 0.35−dmin), −0.1·\|Δω\|, ±100 | `NavEnv.step` |
| 400-step limit (80 s) | `config.MAX_EPISODE_STEPS` |
| SAC, Table 5.2: 256-256 ReLU, Adam 3e-4, γ 0.99, buffer 1M, batch 256, τ 0.005, auto α with target −2, 10k random steps, 500k steps | `config.SAC_HPARAMS`, `train.py` |
| Test every 10k steps on 20 fixed maps, deterministic; keep the best (5.9) | `FixedMapEvalCallback` |
| Domain randomisation (5.8) | `NavEnv._sample_params` |
| Curriculum: open → objects → tight → dynamic (5.8) | `worlds.generate_world`, `CurriculumCallback` |
| Safety stop at 0.2 m in front, regardless of the network (5.8) | `rl_agent_node._control` |

### Choices the report leaves open

* **Goal distance normalisation**: divided by 10 m and clipped to 1 (`MAX_GOAL_DIST`). The node
  must use the same value, and it warns if the policy file says otherwise.
* **Last action** is the command actually sent, scaled back to [−1, 1]: (v/0.15 − 1, ω/1.5).
* **Sectors** are centred on the robot's heading, so sector 0 covers −7.5° to +7.5°. Readings
  below 0.15 m, above 12 m or missing count as 3.5 m, as the report says.
* **d_min** in the reward is the closest *true* range, before noise, so the penalty does not jitter.
* **Domain randomisation ranges**: LiDAR noise 0.5–3 cm, 0–5 % beams dropped plus an occasional
  missing arc, ±2° mounting yaw; speed gain 0.85–1.10, turn gain 0.75–1.05 (skid steer turns less
  than commanded), ±5 % left/right imbalance, up to 5 % wheel-speed noise per substep.
  Tests use the nominal robot (1 cm noise only).
* **Curriculum**: move to the next level when 80 % of the last 100 episodes at the current level
  succeed (at least 50 episodes). 30 % of episodes revisit easier levels so earlier skills are kept.
* **Test maps**: 4 open, 6 objects, 6 tight, 4 dynamic, built from a fixed seed that training
  never uses. Every map is checked so a 0.2 m robot can reach the goal.
* **Best model** = highest test success rate, ties broken by mean return.
* **Safety stop**: forward speed goes to 0 when something is within 0.2 m of the front of the
  body (0.14 m + 0.2 m from `base_link`, ±30°). Turning on the spot is still allowed.
