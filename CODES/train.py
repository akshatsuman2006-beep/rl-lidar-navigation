#!/usr/bin/env python3
"""Train the SAC navigation controller in the 2D simulator (report Chapter 5).

    source ../.venv/bin/activate
    python train.py                       # full run, Table 5.2 settings
    python train.py --total-steps 50000   # quick check

Outputs, in runs/<name>/:
    best_model.zip / best_policy.npz   best model on the 20 test maps
    final_model.zip / final_policy.npz model at the end of training
    checkpoints/step_<n>.zip           one per evaluation
    eval_log.csv                       success / crash / time / return per evaluation
    tb/                                TensorBoard logs  (tensorboard --logdir runs)
"""

import argparse
import csv
import json
import os
import time
from collections import deque

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from nav_rl import config as C
from nav_rl.env import NavEnv
from nav_rl.evaluation import run_episodes, summarize
from nav_rl.export import export_actor
from nav_rl.worlds import make_eval_worlds


class CurriculumCallback(BaseCallback):
    """Unlocks the next level (open -> objects -> tight -> dynamic) once the
    success rate over the last `window` episodes at the current level reaches
    `threshold`."""

    def __init__(self, start_level=0, threshold=0.8, window=100, min_episodes=50, verbose=1):
        super().__init__(verbose)
        self.level = start_level
        self.threshold = threshold
        self.window = window
        self.min_episodes = min_episodes
        self.history = deque(maxlen=window)
        self.promotions = []

    def _on_training_start(self):
        self.training_env.env_method("set_level", self.level)

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if not done or "is_success" not in info:
                continue
            if info["level"] == self.level:
                self.history.append(float(info["is_success"]))
        rate = float(np.mean(self.history)) if self.history else 0.0
        self.logger.record("curriculum/level", self.level)
        self.logger.record("curriculum/success_at_level", rate)
        if (self.level < C.N_LEVELS - 1 and len(self.history) >= self.min_episodes
                and rate >= self.threshold):
            self.level += 1
            self.history.clear()
            self.promotions.append((self.num_timesteps, self.level))
            self.training_env.env_method("set_level", self.level)
            if self.verbose:
                print(f"[curriculum] step {self.num_timesteps}: success {rate:.0%} -> "
                      f"level {self.level} ({C.LEVEL_NAMES[self.level]})", flush=True)
        return True


class FixedMapEvalCallback(BaseCallback):
    """Every `eval_freq` steps: drive the deterministic policy once on each of
    the fixed test maps, log success / crashes / time / score, keep the best
    model, and stop when the score has not improved for `patience` tests."""

    def __init__(self, out_dir, eval_freq=C.EVAL_FREQ, n_maps=C.N_EVAL_MAPS, patience=0,
                 robot=C.DEFAULT_ROBOT, verbose=1):
        super().__init__(verbose)
        self.out_dir = out_dir
        self.eval_freq = eval_freq
        self.robot = robot
        self.worlds = make_eval_worlds(n_maps, radius=C.ROBOT_PROFILES[robot]["radius"])
        self.patience = patience
        self.best_key = (-np.inf, -np.inf)
        self.since_best = 0
        self.last_eval = 0
        self.csv_path = os.path.join(out_dir, "eval_log.csv")
        self.fields = ["timesteps", "success_rate", "crash_rate", "timeout_rate", "mean_return",
                       "mean_time_to_goal", "mean_path_length", "mean_path_ratio",
                       "mean_smoothness", "min_clearance", "wall_time_s"]
        self.t0 = time.time()

    def _on_training_start(self):
        os.makedirs(os.path.join(self.out_dir, "checkpoints"), exist_ok=True)
        with open(self.csv_path, "w", newline="") as f:
            csv.writer(f).writerow(self.fields)

    def _on_step(self):
        if self.num_timesteps - self.last_eval < self.eval_freq:
            return True
        self.last_eval = self.num_timesteps

        def act(obs):
            return self.model.predict(obs, deterministic=True)[0]

        s = summarize(run_episodes(act, self.worlds, robot=self.robot))
        for k, v in s.items():
            if k != "n":
                self.logger.record(f"eval/{k}", v)
        row = dict(s, timesteps=self.num_timesteps, wall_time_s=round(time.time() - self.t0, 1))
        with open(self.csv_path, "a", newline="") as f:
            csv.writer(f).writerow([row[k] for k in self.fields])
        self.model.save(os.path.join(self.out_dir, "checkpoints", f"step_{self.num_timesteps}"))

        key = (s["success_rate"], s["mean_return"])
        improved = key > self.best_key
        if improved:
            self.best_key = key
            self.since_best = 0
            self.model.save(os.path.join(self.out_dir, "best_model"))
            export_actor(self.model, os.path.join(self.out_dir, "best_policy.npz"), self.robot)
        else:
            self.since_best += 1
        if self.verbose:
            print(f"[eval] step {self.num_timesteps:>7}: success {s['success_rate']:.0%} "
                  f"crash {s['crash_rate']:.0%} timeout {s['timeout_rate']:.0%} "
                  f"return {s['mean_return']:7.1f} time-to-goal {s['mean_time_to_goal']:.1f}s"
                  + ("  <- best" if improved else ""), flush=True)
        if self.patience and self.since_best >= self.patience:
            print(f"[eval] no improvement in {self.patience} tests, stopping early.", flush=True)
            return False
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--total-steps", type=int, default=C.TOTAL_TIMESTEPS)
    ap.add_argument("--robot", choices=sorted(C.ROBOT_PROFILES), default=C.DEFAULT_ROBOT,
                    help="report = 0.2 m v6 robot of the report; gazebo = current URDF (0.39 m, track 0.45 m)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", default=None, help="folder name under runs/ (default: timestamp)")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--n-envs", type=int, default=1,
                    help="parallel simulators (1 = one gradient step per simulator step, as in SB3 defaults)")
    ap.add_argument("--eval-freq", type=int, default=C.EVAL_FREQ)
    ap.add_argument("--n-eval-maps", type=int, default=C.N_EVAL_MAPS)
    ap.add_argument("--patience", type=int, default=0,
                    help="stop after this many tests without improvement (0 = never)")
    ap.add_argument("--start-level", type=int, default=0)
    ap.add_argument("--no-curriculum", action="store_true", help="train on the hardest level from the start")
    ap.add_argument("--promote-threshold", type=float, default=0.8)
    ap.add_argument("--promote-window", type=int, default=100)
    ap.add_argument("--no-randomize", action="store_true", help="turn off domain randomisation")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--resume", default=None, help="continue from a saved model .zip")
    args = ap.parse_args()

    name = args.run_name or time.strftime("sac_%Y%m%d_%H%M%S")
    out = os.path.join(args.runs_dir, name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "args.json"), "w") as f:
        json.dump(dict(vars(args), sac=C.SAC_HPARAMS, net_arch=C.NET_ARCH,
                       robot_profile=C.ROBOT_PROFILES[args.robot]), f, indent=2)

    start_level = C.N_LEVELS - 1 if args.no_curriculum else args.start_level
    env_kwargs = dict(level=start_level, randomize=not args.no_randomize, robot=args.robot)
    vec_cls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
    env = make_vec_env(NavEnv, n_envs=args.n_envs, seed=args.seed, env_kwargs=env_kwargs, vec_env_cls=vec_cls)

    if args.resume:
        model = SAC.load(args.resume, env=env, device=args.device,
                         tensorboard_log=os.path.join(out, "tb"))
    else:
        model = SAC(
            "MlpPolicy", env,
            policy_kwargs=dict(net_arch=C.NET_ARCH, activation_fn=torch.nn.ReLU),
            tensorboard_log=os.path.join(out, "tb"),
            seed=args.seed, device=args.device, verbose=0,
            **C.SAC_HPARAMS,
        )

    callbacks = [FixedMapEvalCallback(out, args.eval_freq, args.n_eval_maps, args.patience, args.robot)]
    if not args.no_curriculum:
        callbacks.insert(0, CurriculumCallback(args.start_level, args.promote_threshold, args.promote_window))

    print(f"Training SAC for {args.total_steps:,} steps -> {out}", flush=True)
    print(f"  robot={args.robot} {C.ROBOT_PROFILES[args.robot]}", flush=True)
    print(f"  device={model.device}  n_envs={args.n_envs}  curriculum={not args.no_curriculum}  "
          f"randomize={not args.no_randomize}", flush=True)
    try:
        model.learn(total_timesteps=args.total_steps, callback=CallbackList(callbacks),
                    progress_bar=True, reset_num_timesteps=not args.resume)
    except KeyboardInterrupt:
        print("\nInterrupted, saving the current model.", flush=True)
    model.save(os.path.join(out, "final_model"))
    export_actor(model, os.path.join(out, "final_policy.npz"), args.robot)
    env.close()
    print(f"Done. Best model: {out}/best_model.zip (NumPy actor: {out}/best_policy.npz)", flush=True)


if __name__ == "__main__":
    main()
