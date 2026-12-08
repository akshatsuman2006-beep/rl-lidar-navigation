#!/usr/bin/env python3
"""Test a trained controller in the 2D simulator.

    python evaluate.py runs/<name>/best_model.zip            # 20 fixed test maps
    python evaluate.py runs/<name>/best_policy.npz           # same, NumPy actor (as on the robot)
    python evaluate.py MODEL --maps random --level 2 -n 100  # 100 new random level-2 maps
    python evaluate.py MODEL --randomize                     # with domain randomisation on
    python evaluate.py MODEL --plot results/                 # save a picture of every run
    python evaluate.py MODEL --gif results/                  # animate every run (slow)

Prints the Table 6.3 measures: success rate, crashes, time to goal, path
length and smoothness (mean |change in turn rate| per step, rad/s).
"""

import argparse
import json
import os

import numpy as np

from nav_rl import config as C
from nav_rl.evaluation import run_episodes, summarize
from nav_rl.numpy_policy import NumpyPolicy
from nav_rl.worlds import generate_world, make_eval_worlds


def load_policy(path):
    """Returns (act, robot): the policy and the robot it was trained for."""
    if path.endswith(".npz"):
        pol = NumpyPolicy(path)
        return pol, pol.meta.get("robot")
    from stable_baselines3 import SAC
    model = SAC.load(path, device="cpu")
    robot = None
    args_json = os.path.join(os.path.dirname(os.path.abspath(path)), "args.json")
    if not os.path.exists(args_json):   # checkpoints/step_N.zip
        args_json = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(path))), "args.json")
    if os.path.exists(args_json):
        with open(args_json) as f:
            robot = json.load(f).get("robot")
    return (lambda obs: model.predict(obs, deterministic=True)[0]), robot


def save_plots(records, worlds, out_dir, radius):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from nav_rl.env import draw_world

    os.makedirs(out_dir, exist_ok=True)
    cols = 5
    rows = int(np.ceil(len(records) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for r, w, ax in zip(records, worlds, axes.flat):
        ax.axis("on")
        outcome = "goal" if r["is_success"] else ("CRASH" if r["crashed"] else "timeout")
        draw_world(ax, w, t=r["time"], traj=r["trajectory"], radius=radius,
                   title=f"map {r['map']} ({C.LEVEL_NAMES[w.level]}): {outcome}, {r['time']:.1f}s")
    fig.tight_layout()
    path = os.path.join(out_dir, "all_runs.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"saved {path}")


def save_gifs(act, worlds, out_dir, randomize, robot):
    import imageio.v2 as imageio  # optional: pip install imageio
    from nav_rl.env import NavEnv

    os.makedirs(out_dir, exist_ok=True)
    env = NavEnv(randomize=randomize, worlds=worlds, robot=robot, render_mode="rgb_array")
    for i in range(len(worlds)):
        obs, _ = env.reset(seed=1000 + i, options={"world_index": i})
        frames, done = [env.render()], False
        while not done:
            obs, _, term, trunc, _ = env.step(act(obs))
            done = term or trunc
            frames.append(env.render())
        path = os.path.join(out_dir, f"map_{i:02d}.gif")
        imageio.mimsave(path, frames, duration=C.STEP_DT)
        print(f"saved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="SB3 .zip or exported .npz")
    ap.add_argument("--robot", choices=sorted(C.ROBOT_PROFILES), default=None,
                    help="default: the robot the model was trained for")
    ap.add_argument("--maps", choices=["eval", "random"], default="eval")
    ap.add_argument("-n", "--n-maps", type=int, default=C.N_EVAL_MAPS)
    ap.add_argument("--level", type=int, default=None, help="level for --maps random (default: all levels)")
    ap.add_argument("--seed", type=int, default=12345, help="seed for --maps random")
    ap.add_argument("--randomize", action="store_true", help="apply domain randomisation while testing")
    ap.add_argument("--plot", metavar="DIR", help="save a grid of all runs")
    ap.add_argument("--gif", metavar="DIR", help="save an animation of each run")
    ap.add_argument("--json", metavar="FILE", help="write per-map results and summary to JSON")
    args = ap.parse_args()

    act, trained_robot = load_policy(args.model)
    robot = args.robot or trained_robot or C.DEFAULT_ROBOT
    if trained_robot and robot != trained_robot:
        print(f"warning: model was trained for robot '{trained_robot}', testing on '{robot}'")
    radius = C.ROBOT_PROFILES[robot]["radius"]
    print(f"robot: {robot} {C.ROBOT_PROFILES[robot]}")
    if args.maps == "eval":
        worlds = make_eval_worlds(args.n_maps, radius=radius)
    else:
        rng = np.random.default_rng(args.seed)
        worlds = [generate_world(args.level if args.level is not None else int(rng.integers(C.N_LEVELS)), rng, radius)
                  for _ in range(args.n_maps)]

    records = run_episodes(act, worlds, randomize=args.randomize, keep_traj=bool(args.plot), robot=robot)

    print(f"\n{'map':>3} {'level':>8} {'result':>8} {'time s':>7} {'path m':>7} {'direct m':>8} "
          f"{'return':>8} {'|dw|':>6} {'gap m':>6}")
    for r, w in zip(records, worlds):
        res = "goal" if r["is_success"] else ("crash" if r["crashed"] else "timeout")
        print(f"{r['map']:>3} {C.LEVEL_NAMES[w.level]:>8} {res:>8} {r['time']:7.1f} {r['path_length']:7.2f} "
              f"{r['start_dist']:8.2f} {r['ep_return']:8.1f} {r['smoothness']:6.3f} {r['min_clearance']:6.3f}")

    s = summarize(records)
    print("\nSummary")
    print(f"  success rate      {s['success_rate']:.0%}  ({round(s['success_rate'] * s['n'])}/{s['n']})")
    print(f"  crashes           {s['crash_rate']:.0%}")
    print(f"  timeouts          {s['timeout_rate']:.0%}")
    print(f"  time to goal      {s['mean_time_to_goal']:.1f} s (successful runs)")
    print(f"  path length       {s['mean_path_length']:.2f} m, {s['mean_path_ratio']:.2f}x straight line")
    print(f"  smoothness |dw|   {s['mean_smoothness']:.3f} rad/s per step")
    print(f"  closest gap       {s['min_clearance']:.3f} m (robot edge to obstacle)")
    print(f"  mean return       {s['mean_return']:.1f}")
    for lvl in range(C.N_LEVELS):
        sub = [r for r, w in zip(records, worlds) if w.level == lvl]
        if sub:
            print(f"  {C.LEVEL_NAMES[lvl]:>8}: {sum(r['is_success'] for r in sub)}/{len(sub)} reached")

    if args.plot:
        save_plots(records, worlds, args.plot, radius)
    if args.gif:
        save_gifs(act, worlds, args.gif, args.randomize, robot)
    if args.json:
        clean = [{k: v for k, v in r.items() if k != "trajectory"} for r in records]
        with open(args.json, "w") as f:
            json.dump({"summary": s, "runs": clean}, f, indent=2, default=float)
        print(f"saved {args.json}")


if __name__ == "__main__":
    main()
