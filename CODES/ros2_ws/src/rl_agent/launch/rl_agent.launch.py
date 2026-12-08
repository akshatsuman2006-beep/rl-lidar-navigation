"""ros2 launch rl_agent rl_agent.launch.py [policy_path:=/path/best_policy.npz] [use_sim_time:=true]"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory("rl_agent")
    params = os.path.join(share, "config", "rl_agent.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("policy_path", default_value=os.path.join(share, "models", "policy.npz")),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        Node(
            package="rl_agent",
            executable="rl_agent",
            name="rl_agent",
            output="screen",
            parameters=[params, {
                "policy_path": LaunchConfiguration("policy_path"),
                "use_sim_time": LaunchConfiguration("use_sim_time"),
            }],
        ),
    ])
