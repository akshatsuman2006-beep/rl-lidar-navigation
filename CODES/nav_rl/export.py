"""Export the SAC actor of a Stable-Baselines3 model to a NumPy .npz file
that NumpyPolicy (and the ROS 2 node) can load without PyTorch."""

import json

import numpy as np
import torch.nn as nn

from . import config as C


def export_actor(model, path, robot=C.DEFAULT_ROBOT):
    actor = model.policy.actor
    linears = [m for m in actor.latent_pi if isinstance(m, nn.Linear)] + [actor.mu]
    arrays = {}
    for i, lin in enumerate(linears):
        arrays[f"W{i}"] = lin.weight.detach().cpu().numpy().astype(np.float32)
        arrays[f"b{i}"] = lin.bias.detach().cpu().numpy().astype(np.float32)
    meta = dict(obs_dim=C.OBS_DIM, n_sectors=C.N_SECTORS, sector_cap=C.SECTOR_CAP,
                max_goal_dist=C.MAX_GOAL_DIST, v_scale=C.V_SCALE, w_scale=C.W_SCALE,
                step_dt=C.STEP_DT, num_timesteps=int(model.num_timesteps),
                robot=robot, **{f"robot_{k}": v for k, v in C.ROBOT_PROFILES[robot].items()})
    np.savez(path, n_layers=len(linears), meta=json.dumps(meta), **arrays)
    return path
