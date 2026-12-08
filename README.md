# Learned LiDAR navigation for a low-cost skid-steer robot (SAC + ROS 2 Jazzy)

Minor project: can a controller trained with reinforcement learning in a cheap 2D simulator
drive a low-cost robot better than the standard Nav2 controllers?

* **Report:** [`Project_Report_EndSem.pdf`](Project_Report_EndSem.pdf). Chapter 5 describes the
  learning method implemented here.
* **Code:** [`CODES/`](CODES/). It contains a Gymnasium 2D simulator with 360-beam ray-cast LiDAR,
  Soft Actor-Critic training (Stable-Baselines3) with domain randomisation and a curriculum,
  evaluation on 20 fixed maps, and a ROS 2 Jazzy node (`rl_agent`) that runs the trained policy
  on `/scan` + `/goal_pose` → `/cmd_vel`.

## Results so far

![Paths driven by the trained controller on the 20 fixed test maps](docs/test_maps_120k.png)

These are preliminary results from a **120k-step** training run, about a quarter of the
planned 500k. The deterministic policy was tested once on each of the 20 fixed test maps,
none of which it saw in training:

| Map type | Reached goal |
|---|---|
| Open room | 4 / 4 |
| Boxes | 6 / 6 |
| Tight spaces (doorways, narrow gaps) | 4 / 6 |
| Moving obstacles | 2 / 4 |
| **Total** | **16 / 20 (80 %)**: 2 crashes, 2 timeouts |

Successful runs took 12.2 s on average, with paths only 1.07× the straight-line distance.
The curriculum moved from open rooms to boxes at 41k steps and to tight spaces at 83k.
The target before moving to Gazebo is 90 % or more.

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

## Licence

MIT. See [LICENSE](LICENSE).
