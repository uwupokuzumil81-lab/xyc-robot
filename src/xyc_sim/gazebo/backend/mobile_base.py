#!/usr/bin/env python3
"""Convert body velocity to Gazebo planar and wheel velocity commands."""

import math
from time import monotonic

import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Twist, TwistStamped
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from xyc.contracts import COMMAND_VALIDITY_S, MOBILE_ACTION_SCALE
from xyc_sim.common.robot import PLANAR_JOINTS, base_velocity_targets, simulation_geometry


class MobileBase(Node):
    def __init__(self):
        super().__init__('mobile_base')
        wheel_limit = self.declare_parameter('max_wheel_rad_s', 4.2).value
        self.geometry = simulation_geometry(wheel_limit)
        self.velocity = (0.0, 0.0, 0.0)
        self.command_time = -math.inf
        self.state_time = -math.inf
        self.heading = 0.0
        self.capture_stamp = None
        self.state_pub = self.create_publisher(JointState, 'joint_states', 10)
        self.command_pub = self.create_publisher(Float64MultiArray, 'base_controller/commands', 1)
        self.capture_ack = self.create_publisher(Time, 'capture/base_applied', 1)
        self.create_subscription(Twist, 'cmd_vel', self.on_twist, 1)
        self.create_subscription(TwistStamped, 'capture/base_target', self.on_capture_twist, 1)
        self.create_subscription(JointState, 'kinematic_joint_states', self.on_state, 1)
        self.create_timer(0.02, self.send_velocity, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def on_twist(self, msg):
        self.capture_stamp = None
        values = (msg.linear.x, msg.linear.y, msg.angular.z)
        if not all(map(math.isfinite, values)):
            self.command_time = -math.inf
            return
        limits = MOBILE_ACTION_SCALE[1:]
        bounded = (max(-limit, min(value, limit)) for value, limit in zip(values, limits, strict=True))
        self.velocity = self.geometry.constrain_body_velocity(*bounded)
        self.command_time = monotonic()

    def on_capture_twist(self, msg):
        self.on_twist(msg.twist)
        if math.isfinite(self.command_time):
            self.capture_stamp = msg.header.stamp

    def on_state(self, msg):
        if len(msg.name) != len(msg.position) or PLANAR_JOINTS[2] not in msg.name:
            return
        angle = msg.position[msg.name.index(PLANAR_JOINTS[2])]
        if math.isfinite(angle):
            self.heading = angle
            self.state_time = monotonic()

        indices = [i for i, name in enumerate(msg.name) if name not in PLANAR_JOINTS]
        self.state_pub.publish(JointState(
            header=msg.header,
            name=[msg.name[i] for i in indices],
            position=[msg.position[i] for i in indices],
            velocity=[msg.velocity[i] for i in indices] if len(msg.velocity) == len(msg.name) else [],
            effort=[msg.effort[i] for i in indices] if len(msg.effort) == len(msg.name) else [],
        ))

    def send_velocity(self):
        now = monotonic()
        fresh = now - min(self.command_time, self.state_time) <= COMMAND_VALIDITY_S
        velocity = self.velocity if fresh else (0.0, 0.0, 0.0)
        targets = base_velocity_targets(self.geometry, self.heading, *velocity)
        self.command_pub.publish(Float64MultiArray(data=targets))
        if fresh and self.capture_stamp is not None and self.command_pub.get_subscription_count():
            self.capture_ack.publish(self.capture_stamp)
            self.capture_stamp = None


def main():
    rclpy.init()
    node = MobileBase()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
