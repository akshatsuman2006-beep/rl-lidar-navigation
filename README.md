# Learned LiDAR navigation for a low-cost skid-steer robot (SAC + ROS 2 Jazzy)

Minor project: can a controller trained with reinforcement learning in a cheap 2D simulator
drive a low-cost robot better than the standard Nav2 controllers?

* **Report:** [`Project_Report_EndSem.pdf`](Project_Report_EndSem.pdf). Chapter 5 describes the
  learning method implemented here.
* **Code:** [`CODES/`](CODES/). It contains a Gymnasium 2D simulator with 360-beam ray-cast LiDAR,
  Soft Actor-Critic training (Stable-Baselines3) with domain randomisation and a curriculum,
  evaluation on 20 fixed maps, and a ROS 2 Jazzy node (`rl_agent`) that runs the trained policy
  on `/scan` + `/goal_pose` → `/cmd_vel`.

## Quick start

```bash
cd CODES
./setup_venv.sh && source ../.venv/bin/activate   # Ubuntu 24.04: everything goes in a venv
python -m pytest -q                                # simulator checks
python train.py                                    # 500k SAC steps (~40 min on a laptop CPU)
python evaluate.py runs/<run>/best_model.zip --plot results/
```

See [`CODES/README.md`](CODES/README.md) for training options, the robot profiles (`--robot report`
or `--robot gazebo`), and how to run the policy in Gazebo or on the robot.
