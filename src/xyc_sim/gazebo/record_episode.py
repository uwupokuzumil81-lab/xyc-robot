#!/usr/bin/env python3
"""Record one Gazebo demonstration through the shared LeRobot v3 writer."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args
from std_msgs.msg import Float64MultiArray

from xyc.contracts import COMMAND_VALIDITY_S, checked_action
from xyc.paths import project_root
from xyc.recording.alignment import CaptureBuffer
from xyc.recording.config import checked_config
from xyc_sim.common.recording import finish_episode, open_episode
from xyc_sim.gazebo.backend.robot import SimRobot, acquire_sim_control
from xyc_sim.gazebo.backend.tabletop import GazeboTabletopPoses
from xyc_sim.common.scene import DEFAULT_SCENE, load_scene
from xyc_sim.common.tasks import DEFAULT_EXPERT, TASKS, scripted_task


class EpisodeRecorder(Node):
    def __init__(self, config, data_dir, *, task=None, world_name=None):
        super().__init__('gazebo_recorder', namespace='/sim',
                         cli_args=['--ros-args', '-r', '/clock:=/sim/clock'],
                         parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.config = config
        self.data_dir = data_dir
        self.task = task
        self.world_name = world_name
        self.expert = None
        self.poses = None
        self.writer = None
        self.recording = ExitStack()
        self.buffer = CaptureBuffer(camera_skew_ns=0)
        self.requested_action = None
        self.request_time = -math.inf
        self.pending_observation = None
        self.last_sample_ns = None
        self.first_sample_wall = self.last_sample_wall = None
        self.last_clock = 0
        self.sequence = 0
        self.count = 0
        self.robot = SimRobot(self, self.buffer)
        if self.task is None:
            self.create_subscription(Float64MultiArray, 'capture/action', self.on_action, 1)
        self.create_timer(.004, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def on_action(self, message):
        self.requested_action = checked_action(list(message.data))
        self.request_time = monotonic()

    def finish_command(self, now_ns):
        retry_base = self.task is not None or monotonic() - self.request_time <= COMMAND_VALIDITY_S
        command = self.robot.take_acknowledged_command(now_ns, retry_base=retry_base)
        if command is None:
            return
        self.sequence += 1
        timing = {'sequence': self.sequence, 'generated_ns': command.sent_ns, 'sent_ns': command.sent_ns}
        self.buffer.add_command({**timing, 'kind': 'arms', 'targets': command.action[:14],
                                 'accepted_ns': command.arms_accepted_ns, 'calibration_ids': self.robot.coordinates.ids,
                                 'sessions': [self.robot.session] * 2})
        self.buffer.add_command({**timing, 'kind': 'mobile', 'targets': command.action[14:],
                                 'accepted_ns': command.mobile_accepted_ns,
                                 'session': self.robot.session})
        capture = self.buffer.pick(now_ns, observation=self.pending_observation)
        if capture is None:
            raise RuntimeError(f'Gazebo action did not align with its observation: {self.buffer.reason}')
        self.writer.add(capture)
        self.last_sample_wall = monotonic()
        if self.first_sample_wall is None:
            self.first_sample_wall = self.last_sample_wall
        self.count += 1
        self.last_sample_ns = capture.stamp_ns
        self.pending_observation = None

    def tick(self):
        now = self.get_clock().now()
        stamp = now.nanoseconds
        if stamp < self.last_clock:
            raise RuntimeError('Gazebo clock went backwards during capture')
        self.last_clock = stamp
        if not stamp or self.robot.coordinates is None:
            return
        if self.pending_observation is not None:
            self.finish_command(stamp)
        if self.pending_observation is not None or self.task_done or self.count >= self.config['episode_frames']:
            return
        if self.task is None and monotonic() - self.request_time > COMMAND_VALIDITY_S:
            return
        if self.writer is None:
            if not self.robot.ready(now):
                return
            if self.task is not None:
                self.expert = self.task.create_expert(self.robot.description, self.robot.coordinates,
                                                      self.get_logger().info)
                self.poses = GazeboTabletopPoses(self.world_name, self.task.objects)
            self.buffer.reset(stamp, self.config['fps'], 'mobile')
            self.writer = self.recording.enter_context(open_episode(self.data_dir, self.config, self.robot))
        with self.buffer.lock:
            observation = self.buffer.match(stamp)
            if observation is not None:
                if stamp - observation.end_ns > 100_000_000:
                    self.buffer.consume(observation)
                else:
                    action = (self.expert.action(observation.state, stamp, self.poses.latest)
                              if self.expert else self.requested_action)
                    if action is not None:
                        interval = (1. / self.config['fps'] if self.last_sample_ns is None else
                                    min(.1, (observation.stamp_ns - self.last_sample_ns) / 1e9))
                        self.robot.send(now, action, interval)
                        self.pending_observation = observation

    @property
    def task_done(self):
        return self.expert is not None and self.expert.result is not None and self.pending_observation is None

    def run(self):
        deadline = monotonic() + 45.
        source = 'scripted task inputs' if self.task is not None else '/sim/capture/action'
        print(f'Waiting for Gazebo cameras, controllers and {source}.', flush=True)
        interruption = None
        try:
            while self.count < self.config['episode_frames'] and not self.task_done:
                before = self.count
                rclpy.spin_once(self, timeout_sec=.01)
                if self.count > before:
                    deadline = monotonic() + 4.
                source_stalled = (self.last_sample_ns is not None
                                  and self.last_clock - self.last_sample_ns > 500_000_000)
                if source_stalled or monotonic() > deadline:
                    interruption = self.buffer.reason or 'no fresh action or simulation clock'
                    break
        except KeyboardInterrupt:
            interruption = 'stopped by operator'
        finally:
            self.robot.stop_base()
        if self.writer is None or self.count < 2:
            raise RuntimeError(f'No complete Gazebo episode to save: {interruption or self.buffer.reason}')
        _, result = finish_episode(self.writer, self.expert, interruption=interruption,
                                   confirmed=self.pending_observation is None)
        result['wall_capture_fps'] = (self.count - 1) / (self.last_sample_wall - self.first_sample_wall)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--task', help='Task instruction to store in the dataset')
    parser.add_argument('--scene', default=DEFAULT_SCENE, help='Scene used by the scripted task')
    expert = parser.add_mutually_exclusive_group()
    expert.add_argument('--expert', choices=TASKS, help='Generate actions using a scripted task')
    expert.add_argument('--pick-place', dest='expert', action='store_const', const=DEFAULT_EXPERT,
                        help=argparse.SUPPRESS)
    parser.add_argument('--stack-order', help='Stack colors from bottom to top, e.g. green,blue,orange')
    parser.add_argument('--data-dir', type=Path, default=project_root() / 'data' / 'datasets')
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--episode-frames', type=int)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(remove_ros_args(args=sys.argv)[1:])
    lease = None
    node = None
    try:
        task = scripted_task(args.expert, args.stack_order)
        if args.task is None and task is None:
            parser.error('--task is required for externally commanded recording')
        if args.expert == 'stack' and args.task is not None and args.task != task.instruction:
            raise ValueError('Use --stack-order to set the stack task instruction')
        scene = load_scene(args.scene) if task else None
        config = checked_config({
            'dataset': args.dataset, 'task': args.task if args.task is not None else task.instruction,
            'fps': args.fps, 'resume': args.resume,
            'episode_frames': args.episode_frames if args.episode_frames is not None else (
                task.episode_frames if task else 300),
        })
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        lease = acquire_sim_control(rclpy.get_default_context().get_domain_id())
        node = EpisodeRecorder(config, args.data_dir, task=task, world_name=scene.world_name if scene else None)
        print(json.dumps(node.run(), indent=2, ensure_ascii=False), flush=True)
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f'Gazebo capture: {exc}', file=sys.stderr)
        return 1
    finally:
        try:
            if node is not None:
                try:
                    node.recording.close()
                finally:
                    node.destroy_node()
        finally:
            if lease is not None:
                os.close(lease)
            rclpy.try_shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
