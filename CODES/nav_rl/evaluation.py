"""Deterministic testing on a fixed set of maps (Section 5.9 and Table 6.3)."""

import numpy as np

from .env import NavEnv

EVAL_EPISODE_SEED = 777


def run_episodes(act, worlds, randomize=False, seed=EVAL_EPISODE_SEED, keep_traj=False,
                 robot="report"):
    """Run one episode per world with a deterministic policy.

    act: function obs -> action in [-1, 1]^2
    Returns a list of dicts, one per map (the env's end-of-episode info plus
    the map index, level and straight-line distance).
    """
    env = NavEnv(randomize=randomize, worlds=worlds, robot=robot)
    records = []
    for i in range(len(worlds)):
        obs, _ = env.reset(seed=seed + i, options={"world_index": i})
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(act(obs))
            done = term or trunc
        info = dict(info, map=i)
        if keep_traj:
            info["trajectory"] = np.array(env.trajectory)
        records.append(info)
    env.close()
    return records


def summarize(records):
    succ = [r for r in records if r["is_success"]]
    n = len(records)
    out = dict(
        n=n,
        success_rate=len(succ) / n,
        crash_rate=sum(r["crashed"] for r in records) / n,
        timeout_rate=sum(r["timeout"] for r in records) / n,
        mean_return=float(np.mean([r["ep_return"] for r in records])),
        mean_smoothness=float(np.mean([r["smoothness"] for r in records])),
        min_clearance=float(np.min([r["min_clearance"] for r in records])),
    )
    out["mean_time_to_goal"] = float(np.mean([r["time"] for r in succ])) if succ else float("nan")
    out["mean_path_length"] = float(np.mean([r["path_length"] for r in succ])) if succ else float("nan")
    # path length / straight-line distance, 1.0 = perfectly direct
    out["mean_path_ratio"] = (float(np.mean([r["path_length"] / r["start_dist"] for r in succ]))
                              if succ else float("nan"))
    return out
