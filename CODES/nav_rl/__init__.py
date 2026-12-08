"""2D LiDAR navigation simulator and SAC training code (report Chapter 5)."""

from gymnasium.envs.registration import register

register(id="LidarNav2D-v0", entry_point="nav_rl.env:NavEnv")
