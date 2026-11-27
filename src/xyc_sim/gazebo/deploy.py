"""Run the shared policy runtime against live Gazebo observations and controls."""

from contextlib import ExitStack
import os
from time import monotonic

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.signals import SignalHandlerOptions

from xyc.contracts import COMMAND_VALIDITY_S
from xyc.observation import ObservationBuffer
from xyc.runtime.policy_executor import CommandResult
from xyc_sim.common.deploy import load_sim_policy, run_sim_policy

from .backend.robot import SimRobot, acquire_sim_control


MAX_FRAME_AGE_NS = 100_000_000


class GazeboRuntime:
    def __init__(self, node):
        self.node = node
        self.buffer = ObservationBuffer(camera_skew_ns=0)
        self.robot = SimRobot(node, self.buffer)
        self.clock_ns = 0
        self.after_ns = 0
        self.frame_ns = 0
        self.interval = 0.
        self.started = False

    def now(self):
        now = self.node.get_clock().now()
        if now.nanoseconds < self.clock_ns:
            raise RuntimeError('Gazebo clock went backwards during policy execution')
        self.clock_ns = now.nanoseconds
        return now

    def spin_until(self, deadline):
        remaining = deadline - monotonic()
        if remaining <= 0:
            return False
        rclpy.spin_once(self.node, timeout_sec=min(.005, remaining))
        return True

    def prepare(self, assets, fps):
        deadline = monotonic() + 45.
        while self.spin_until(deadline):
            now = self.now()
            if not now.nanoseconds or self.robot.coordinates is None:
                continue
            self.robot.coordinates.check_assets(assets)
            if self.robot.ready(now):
                self.buffer.reset(now.nanoseconds, fps, 'mobile')
                return
        raise TimeoutError('Timed out waiting for the Gazebo clock, robot description and controllers')

    def capture(self, timeout):
        started = monotonic()
        deadline = started + timeout
        while self.spin_until(deadline):
            now = self.now().nanoseconds
            frame = self.buffer.pick(now)
            if (frame is None or frame.stamp_ns <= self.after_ns or min(frame.state_stamps_ns) <= self.after_ns
                    or now - frame.stamp_ns > MAX_FRAME_AGE_NS):
                continue
            self.interval = (min(.1, (frame.stamp_ns - self.frame_ns) / 1e9)
                             if self.frame_ns else 1. / self.buffer.fps)
            self.frame_ns = frame.stamp_ns
            return frame.live_sample(source_clock='gazebo_ros', now_ns=now, elapsed_s=monotonic() - started)
        raise TimeoutError(f'No fresh aligned Gazebo observation: {self.buffer.reason or "waiting for a frame after the last action"}')

    def wait_for_ack(self, deadline):
        while self.spin_until(deadline):
            result = self.robot.take_acknowledged_command(self.now().nanoseconds, retry_base=True)
            if result is not None:
                return result
        raise self.robot.acknowledgement_timeout()

    def dispatch(self, command, *, sequence, valid_for_s, before_send=None):
        deadline = monotonic() + valid_for_s
        if before_send is not None and not before_send():
            return None
        now = self.now()
        if monotonic() >= deadline or now.nanoseconds - self.frame_ns > MAX_FRAME_AGE_NS:
            raise TimeoutError('Gazebo observation or action expired before dispatch')
        mobile = command['mobile_command']
        action = [*command['arm_position_normalized'], mobile['lift'], mobile['x'], mobile['y'], mobile['yaw']]
        self.started = True
        self.robot.send(now, action, self.interval)
        accepted = self.wait_for_ack(deadline)
        self.after_ns = max(accepted.arms_accepted_ns, accepted.mobile_accepted_ns)
        feedback_stamp = self.robot.state_stamp_ns
        fresh_feedback = feedback_stamp > accepted.sent_ns
        return CommandResult(
            accepted=True, command_id=str(sequence), source_time_ns=self.after_ns, source_clock='gazebo_ros',
            feedback_state=self.robot.state if fresh_feedback else None,
            feedback_time_ns=feedback_stamp if fresh_feedback else None,
            feedback_clock='gazebo_ros' if fresh_feedback else None,
        )

    def stop(self):
        if self.started:
            self.robot.hold(self.node.get_clock().now())
            self.wait_for_ack(monotonic() + COMMAND_VALIDITY_S)

    fault_stop = stop


def deploy(checkpoint, **options):
    policy = load_sim_policy(checkpoint, **options)
    adapter, manifest, _, _ = policy
    with ExitStack() as stack:
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        stack.callback(rclpy.try_shutdown)
        stack.callback(os.close, acquire_sim_control(rclpy.get_default_context().get_domain_id()))
        node = Node('gazebo_policy', namespace='/sim', cli_args=['--ros-args', '-r', '/clock:=/sim/clock'],
                    parameter_overrides=[Parameter('use_sim_time', value=True)])
        stack.callback(node.destroy_node)
        runtime = GazeboRuntime(node)
        runtime.prepare(manifest['robot_assets'], int(adapter.schema.fps))
        return run_sim_policy(runtime, policy, backend='gazebo', **options)
