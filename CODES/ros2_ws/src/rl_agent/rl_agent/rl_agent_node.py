"""rl_agent: runs the trained SAC controller on ROS 2 Jazzy (Sections 3.3, 5.8).

Subscribes
    /scan       sensor_msgs/LaserScan     (rplidar_ros, or Gazebo via ros_gz_bridge)
    /goal_pose  geometry_msgs/PoseStamped (RViz "2D Goal Pose", or any node)
Publishes
    /cmd_vel    geometry_msgs/Twist (or TwistStamped if use_stamped:=true)
    ~/goal_reached std_msgs/Bool      (true once per reached goal)
Services
    ~/cancel    std_srvs/Trigger      (drop the current goal and stop)

Every 0.2 s (5 Hz, matching the 0.2 s training step) it builds the same
28-value state the simulator produced, runs the NumPy copy of the actor
(no noise, mean action) and sends v = 0.15 (a1 + 1), w = 1.5 a2.

The goal is converted into base_link with tf2 on every step, so it can be
given in map (with SLAM/AMCL running) or odom.

The LiDAR pose in base_link is read from tf once (or set by parameters), and
every hit point is moved to the robot centre, because the simulator's LiDAR
sits at the centre. In the Gazebo model the LiDAR is 0.15 m ahead of base_link.

Safety: independent of the network, if any reading in the front cone is
closer than safety_stop_distance to the front of the robot, forward speed is
set to 0 (turning on the spot is still allowed so it can turn away).
"""

import math
import os

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, Twist, TwistStamped
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from .numpy_policy import NumpyPolicy
from .observation import action_to_command, build_observation, wrap_angle


def _yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _rotate(q, v):
    """Rotate vector v by quaternion q (x, y, z, w)."""
    x, y, z, w = q.x, q.y, q.z, q.w
    vx, vy, vz = v
    # t = 2 * cross(q.xyz, v); v' = v + w * t + cross(q.xyz, t)
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return (vx + w * tx + y * tz - z * ty,
            vy + w * ty + z * tx - x * tz,
            vz + w * tz + x * ty - y * tx)


class RLAgent(Node):
    def __init__(self):
        super().__init__("rl_agent")
        default_policy = os.path.join(get_package_share_directory("rl_agent"), "models", "policy.npz")
        p = self.declare_parameter
        p("policy_path", default_policy)
        p("scan_topic", "/scan")
        p("goal_topic", "/goal_pose")
        p("cmd_vel_topic", "/cmd_vel")
        p("base_frame", "base_link")
        p("use_stamped", False)
        p("control_rate", 5.0)             # Hz; training used 0.2 s steps
        p("goal_tolerance", 0.2)           # m, as in training
        p("max_goal_distance", 10.0)       # m, must match training (config.MAX_GOAL_DIST)
        p("safety_stop_distance", 0.2)     # m in front of the robot body
        p("front_offset", -1.0)            # m from base_link to the front of the body; <0 = from policy file
        p("safety_half_angle_deg", 30.0)
        p("scan_timeout", 0.5)             # s since the last scan arrived -> stop
        # LiDAR pose in base_frame; NaN = read it from tf (base_frame <- scan frame)
        p("lidar_x_offset", float("nan"))
        p("lidar_y_offset", float("nan"))
        p("lidar_yaw_offset", float("nan"))
        p("speed_scale", 1.0)              # extra limit for first tests on the real robot

        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.base_frame = gp("base_frame")
        self.policy = NumpyPolicy(gp("policy_path"))
        if self.policy.obs_dim != 28:
            raise RuntimeError(f"policy expects {self.policy.obs_dim} inputs, this node builds 28")
        meta_gd = self.policy.meta.get("max_goal_dist")
        if meta_gd is not None and abs(meta_gd - gp("max_goal_distance")) > 1e-6:
            self.get_logger().warn(f"max_goal_distance={gp('max_goal_distance')} but the policy was "
                                   f"trained with {meta_gd}")
        robot = self.policy.meta.get("robot", "report")
        self.front_offset = gp("front_offset")
        if self.front_offset < 0:
            self.front_offset = float(self.policy.meta.get("robot_front_offset", 0.14))
        self.get_logger().info(f"loaded policy {gp('policy_path')} "
                               f"(trained {self.policy.meta.get('num_timesteps', '?')} steps for robot '{robot}', "
                               f"radius {self.policy.meta.get('robot_radius', 0.2)} m); "
                               f"safety stop {gp('safety_stop_distance')} m ahead of front at {self.front_offset} m")

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.use_stamped = gp("use_stamped")
        self.cmd_pub = self.create_publisher(TwistStamped if self.use_stamped else Twist,
                                             gp("cmd_vel_topic"), 10)
        self.reached_pub = self.create_publisher(Bool, "~/goal_reached", 10)
        self.create_subscription(LaserScan, gp("scan_topic"), self._on_scan, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, gp("goal_topic"), self._on_goal, 10)
        self.create_service(Trigger, "~/cancel", self._on_cancel)

        self.scan = None
        self.scan_arrival = None
        self.scan_key = None
        self.mount = None          # (x, y, yaw) of the LiDAR in base_frame
        self.goal = None
        self.last_v, self.last_w = 0.0, 0.0
        self.stopped = True
        self.create_timer(1.0 / gp("control_rate"), self._control)

    # ---------------------------------------------------------------- inputs
    def _on_scan(self, msg):
        # arrival time on our own clock, so the age check works with and without use_sim_time
        self.scan = msg
        self.scan_arrival = self.get_clock().now()

    def _on_goal(self, msg):
        self.goal = msg
        self.last_v, self.last_w = 0.0, 0.0
        self.get_logger().info(f"new goal ({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f}) "
                               f"in '{msg.header.frame_id}'")

    def _on_cancel(self, _req, res):
        self.goal = None
        self._stop()
        res.success, res.message = True, "goal cancelled"
        return res

    # ---------------------------------------------------------------- helpers
    def _lidar_mount(self, msg):
        """(x, y, yaw) of the scan frame in base_frame, from parameters or tf (cached)."""
        if self.mount is not None:
            return self.mount
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        vals = [gp("lidar_x_offset"), gp("lidar_y_offset"), gp("lidar_yaw_offset")]
        if any(math.isnan(v) for v in vals):
            try:
                tf = self.tf_buffer.lookup_transform(self.base_frame, msg.header.frame_id, Time())
            except TransformException as e:
                self.get_logger().warn(f"no tf {self.base_frame} <- {msg.header.frame_id} ({e}); "
                                       "set lidar_x/y/yaw_offset", throttle_duration_sec=5.0)
                return None
            t = tf.transform.translation
            from_tf = [t.x, t.y, _yaw(tf.transform.rotation)]
            vals = [f if math.isnan(v) else v for v, f in zip(vals, from_tf)]
        self.mount = tuple(vals)
        self.get_logger().info(f"LiDAR in {self.base_frame}: x={vals[0]:.3f} m, y={vals[1]:.3f} m, "
                               f"yaw={math.degrees(vals[2]):.1f} deg")
        return self.mount

    def _scan_in_base(self, msg):
        """Ranges and angles as seen from the centre of base_frame.

        The simulator's LiDAR sits at the robot centre, so each hit point is
        moved from the LiDAR's position to the centre before the sectors are
        built. Missing readings stay missing (inf)."""
        mount = self._lidar_mount(msg)
        if mount is None:
            return None
        mx, my, myaw = mount
        n = len(msg.ranges)
        key = (msg.angle_min, msg.angle_increment, n, mount)
        if key != self.scan_key:
            self.scan_key = key
            self.beam_dirs = myaw + msg.angle_min + msg.angle_increment * np.arange(n)
        r = np.asarray(msg.ranges, dtype=np.float64)
        # respect the driver's own limits as well as the ones used in training
        valid = np.isfinite(r) & (r >= msg.range_min) & (r <= msg.range_max)
        px = mx + np.where(valid, r, 0.0) * np.cos(self.beam_dirs)
        py = my + np.where(valid, r, 0.0) * np.sin(self.beam_dirs)
        ranges = np.where(valid, np.hypot(px, py), np.inf)
        angles = np.where(valid, np.arctan2(py, px), wrap_angle(self.beam_dirs))
        return ranges, angles

    def _goal_in_base(self):
        """(distance, bearing) of the goal from base_link, or None."""
        g = self.goal
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, g.header.frame_id, Time(),
                                                 timeout=Duration(seconds=0.05))
        except TransformException as e:
            self.get_logger().warn(f"cannot transform goal into {self.base_frame}: {e}",
                                   throttle_duration_sec=2.0)
            return None
        r = _rotate(tf.transform.rotation, (g.pose.position.x, g.pose.position.y, g.pose.position.z))
        t = tf.transform.translation
        gx, gy = r[0] + t.x, r[1] + t.y
        return math.hypot(gx, gy), math.atan2(gy, gx)

    def _publish(self, v, w):
        if self.use_stamped:
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self.base_frame
            tw = msg.twist
        else:
            msg = tw = Twist()
        tw.linear.x, tw.angular.z = float(v), float(w)
        self.cmd_pub.publish(msg)

    def _stop(self):
        if not self.stopped:
            self._publish(0.0, 0.0)
            self.stopped = True
        self.last_v, self.last_w = 0.0, 0.0

    # ---------------------------------------------------------------- control loop
    def _control(self):
        if self.goal is None:
            self._stop()
            return
        scan = self.scan
        if scan is None:
            self.get_logger().warn("waiting for scans", throttle_duration_sec=5.0)
            self._stop()
            return
        age = (self.get_clock().now() - self.scan_arrival).nanoseconds * 1e-9
        if age > self.get_parameter("scan_timeout").value:
            self.get_logger().warn(f"scan is {age:.2f} s old, stopping", throttle_duration_sec=2.0)
            self._stop()
            return
        sb = self._scan_in_base(scan)
        goal = self._goal_in_base()
        if sb is None or goal is None:
            self._stop()
            return
        dist, bearing = goal
        ranges, angles = sb

        if dist < self.get_parameter("goal_tolerance").value:
            self.get_logger().info("goal reached")
            self.goal = None
            self._stop()
            self.reached_pub.publish(Bool(data=True))
            return

        obs = build_observation(ranges, angles, dist, bearing, self.last_v, self.last_w,
                                self.get_parameter("max_goal_distance").value)
        v, w = action_to_command(self.policy(obs))
        scale = self.get_parameter("speed_scale").value
        v, w = v * scale, w * scale

        # hard safety stop, independent of the network
        half = math.radians(self.get_parameter("safety_half_angle_deg").value)
        front = np.abs(angles) <= half
        fr = ranges[front & np.isfinite(ranges)]
        limit = self.front_offset + self.get_parameter("safety_stop_distance").value
        if fr.size and fr.min() < limit and v > 0.0:
            self.get_logger().warn(f"safety stop: obstacle {fr.min():.2f} m ahead",
                                   throttle_duration_sec=1.0)
            v = 0.0

        self._publish(v, w)
        self.stopped = False
        self.last_v, self.last_w = v, w


def main(args=None):
    rclpy.init(args=args)
    node = RLAgent()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node._publish(0.0, 0.0)
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
