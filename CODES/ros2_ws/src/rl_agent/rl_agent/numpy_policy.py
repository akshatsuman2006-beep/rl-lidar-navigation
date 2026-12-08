"""A NumPy-only copy of the trained SAC actor, for running on the robot.

The ROS 2 node uses this so the Raspberry Pi 5 needs neither PyTorch nor
Stable-Baselines3. ros2_ws/src/rl_agent/rl_agent/numpy_policy.py is an
identical copy (checked by tests/test_env.py).

At run time the noise is switched off and the mean is used (Section 5.5):
    a = tanh(mu(s)),  mu = Linear -> ReLU -> Linear -> ReLU -> Linear
"""

import json

import numpy as np


class NumpyPolicy:
    def __init__(self, path):
        data = np.load(path, allow_pickle=False)
        n = int(data["n_layers"])
        self.weights = [data[f"W{i}"].astype(np.float32) for i in range(n)]
        self.biases = [data[f"b{i}"].astype(np.float32) for i in range(n)]
        self.meta = json.loads(str(data["meta"])) if "meta" in data else {}
        self.obs_dim = self.weights[0].shape[1]
        self.act_dim = self.weights[-1].shape[0]

    def __call__(self, obs):
        """Deterministic action in [-1, 1]^act_dim for one observation."""
        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        if x.shape[0] != self.obs_dim:
            raise ValueError(f"expected {self.obs_dim} inputs, got {x.shape[0]}")
        last = len(self.weights) - 1
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            x = W @ x + b
            if i < last:
                x = np.maximum(x, 0.0)
        return np.tanh(x)
