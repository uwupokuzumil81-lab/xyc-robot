"""Read simulated AlohaMini observations and confirm ROS control commands."""

from dataclasses import dataclass, field
import math
from time import monotonic
from uuid import uuid4

import cv2
from builtin_interfaces.msg import Duration, Time
from control_msgs.msg import JointTrajectoryControllerState
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist, TwistStamped
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from xyc.contracts import ARM_NAMES, CAMERAS, COMMAND_VALIDITY_S, SIDES
from xyc.locking import acquire_file_lock
from xyc.paths import project_root
from xyc.robot.profile import robot_profile

from xyc_sim.common.robot import ARM_JOINTS, LIFT_JOINT, PLANAR_JOINTS, SimCoordinates


TRAJECTORY_JOINTS = {
    'left_arm_controller': ARM_JOINTS[:6],
    'left_gripper_controller': ARM_JOINTS[6:7],
    'right_arm_controller': ARM_JOINTS[7:13],
    'right_gripper_controller': ARM_JOINTS[13:14],
    'lift_controller': (LIFT_JOINT,),
}


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def acquire_sim_control(domain_id):
    runtime_dir = project_root() / '.runtime'
    runtime_dir.mkdir(exist_ok=True)
    try:
        return acquire_file_lock(runtime_dir / f'gazebo-record-{domain_id}.lock')
    except BlockingIOError as exc:
        raise RuntimeError(f'Gazebo ROS domain {domain_id} already has a recorder or policy controller') from exc


@dataclass
class _PendingCommand:
    action: list[float]
    positions: dict[str, float]
    sent_ns: int
    base_target: TwistStamped
    base_sent_wall: float
    accepted: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class AcknowledgedCommand:
    action: list[float]
    sent_ns: int
    arms_accepted_ns: int
    mobile_accepted_ns: int


class SimRobot:
    """Gazebo robot I/O within a caller's ROS node."""

    def __init__(self, node, buffer):
        self.node = node
        self.buffer = buffer
        self.session = f'gazebo-{uuid4().hex}'
        self.description = None
        self.coordinates = None
        self.state = None
        self.state_stamp_ns = 0
        self.state_wall = -math.inf
        self.hold_positions = None
        self.lift_position = 0.
        self.lift_direction = 0.
        self.lift_goal = 0.
        self.pending = None
        self.base_probe = None
        self.base_probe_wall = -math.inf
        self.base_ready = False
        profile = robot_profile()
        self.height, self.width = profile.image_size
        self.bridge = CvBridge()
        self.jpeg_quality = {name: [cv2.IMWRITE_JPEG_QUALITY, profile.cameras[name]['jpeg_quality']]
                             for name in CAMERAS}

        node.create_subscription(String, 'robot_description', self.on_description,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        node.create_subscription(JointState, 'kinematic_joint_states', self.on_joints, qos_profile_sensor_data)
        node.create_subscription(Time, 'capture/base_applied', self.on_base_ack, 1)
        self.base = node.create_publisher(TwistStamped, 'capture/base_target', 1)
        self.base_stop = node.create_publisher(Twist, 'cmd_vel', 1)
        self.trajectories = {}
        for name in TRAJECTORY_JOINTS:
            self.trajectories[name] = node.create_publisher(JointTrajectory, f'{name}/joint_trajectory', 1)
            node.create_subscription(JointTrajectoryControllerState, f'{name}/controller_state',
                                     lambda msg, group=name: self.on_reference(group, msg), qos_profile_sensor_data)
        for name in CAMERAS:
            node.create_subscription(Image, f'camera/{name}/image_raw',
                                     lambda msg, camera=name: self.on_camera(camera, msg), 4)

    def on_description(self, message):
        if self.coordinates is None:
            self.coordinates = SimCoordinates(message.data)
            self.description = message.data

    def on_camera(self, name, message):
        stamp = stamp_ns(message.header.stamp)
        if stamp <= 0:
            return
        if (message.height, message.width) != (self.height, self.width):
            raise ValueError(f'{name}: unexpected Gazebo image dimensions')
        frame = self.bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
        ok, jpeg = cv2.imencode('.jpg', frame, self.jpeg_quality[name])
        if not ok:
            raise ValueError(f'{name}: failed to encode Gazebo camera frame')
        self.buffer.add_camera(name, stamp, jpeg.tobytes())

    def on_joints(self, message):
        stamp = stamp_ns(message.header.stamp)
        if self.coordinates is None or stamp <= 0 or len(message.name) != len(message.position):
            return
        if len(message.name) != len(message.velocity):
            return
        positions = dict(zip(message.name, message.position, strict=True))
        velocities = dict(zip(message.name, message.velocity, strict=True))
        if any(not math.isfinite(positions.get(joint, math.nan))
               for joint in (*ARM_JOINTS, LIFT_JOINT, *PLANAR_JOINTS)) or any(
                   not math.isfinite(velocities.get(joint, math.nan)) for joint in PLANAR_JOINTS):
            return
        if stamp <= self.state_stamp_ns:
            return
        arms, mobile = self.coordinates.state(positions, velocities)
        self.state, self.state_stamp_ns = [*arms, *mobile], stamp
        self.state_wall = monotonic()
        self.hold_positions = {name: positions[name] for name in (*ARM_JOINTS, LIFT_JOINT)}
        self.lift_position = positions[LIFT_JOINT]
        for index, side in enumerate(SIDES):
            joints = slice(index * 7, (index + 1) * 7)
            self.buffer.add_arm(side, {
                'stamp_ns': stamp, 'names': list(ARM_NAMES[joints]), 'state': arms[joints], 'valid': True,
                'state_stamps_ns': [stamp] * 7, 'session': self.session,
                'calibration_id': self.coordinates.ids[index],
                'mobile': {'valid': True, 'state': mobile},
            })

    def on_reference(self, group, message):
        pending = self.pending
        stamp = stamp_ns(message.header.stamp)
        if pending is None or group in pending.accepted or stamp <= pending.sent_ns:
            return
        names = TRAJECTORY_JOINTS[group]
        if tuple(message.joint_names) == names and len(message.reference.positions) == len(names) and all(
                abs(value - pending.positions[name]) < 0.0001
                for name, value in zip(names, message.reference.positions, strict=True)):
            pending.accepted[group] = stamp

    def on_base_ack(self, stamp):
        if self.pending is not None and stamp_ns(stamp) == self.pending.sent_ns:
            self.pending.accepted['base'] = self.node.get_clock().now().nanoseconds
        elif self.base_probe is not None and stamp == self.base_probe.header.stamp:
            self.base_ready = True
            self.base_probe = None

    def check_base_ready(self, now):
        if self.base_ready:
            return True
        wall = monotonic()
        if wall - self.base_probe_wall >= .06:
            if self.base_probe is None:
                self.base_probe = TwistStamped()
                self.base_probe.header.stamp = now.to_msg()
            self.base.publish(self.base_probe)
            self.base_probe_wall = wall
        return False

    def ready(self, now):
        return (self.coordinates is not None and self.base.get_subscription_count()
                and all(publisher.get_subscription_count() for publisher in self.trajectories.values())
                and self.check_base_ready(now))

    def send(self, now, action, interval):
        if self.pending is not None:
            raise RuntimeError('Previous Gazebo command is still awaiting confirmation')
        positions, self.lift_direction, velocity = self.coordinates.action_targets(
            action, lift_position=self.lift_position, lift_goal=self.lift_goal,
            lift_direction=self.lift_direction, interval=interval,
        )
        self.lift_goal = positions[LIFT_JOINT]
        self._publish(now, action, positions, velocity)

    def hold(self, now):
        self.stop_base()
        self.pending = None
        if (self.hold_positions is None or monotonic() - self.state_wall > COMMAND_VALIDITY_S
                or not 0 <= now.nanoseconds - self.state_stamp_ns <= COMMAND_VALIDITY_S * 1e9):
            raise RuntimeError('Gazebo arm/lift hold not confirmed: no fresh joint feedback')
        self._publish(now, [*self.state[:14], 0., 0., 0., 0.], self.hold_positions, (0., 0., 0.))

    def _publish(self, now, action, positions, velocity):
        message = TwistStamped()
        message.header.stamp = now.to_msg()
        message.twist.linear.x, message.twist.linear.y, message.twist.angular.z = velocity
        self.pending = _PendingCommand(action, positions, now.nanoseconds, message, monotonic())
        for group, names in TRAJECTORY_JOINTS.items():
            self.trajectories[group].publish(JointTrajectory(
                joint_names=list(names), points=[JointTrajectoryPoint(
                    positions=[positions[name] for name in names], time_from_start=Duration(nanosec=1))]))
        self.base.publish(message)

    def take_acknowledged_command(self, now_ns, *, retry_base):
        pending = self.pending
        if pending is None:
            return None
        missing = {*TRAJECTORY_JOINTS, 'base'} - pending.accepted.keys()
        if missing:
            if now_ns - pending.sent_ns > 250_000_000:
                raise self.acknowledgement_timeout()
            wall = monotonic()
            if 'base' in missing and retry_base and wall - pending.base_sent_wall >= .045:
                # A velocity setpoint is idempotent. Retry the same stamp until its ack arrives.
                self.base.publish(pending.base_target)
                pending.base_sent_wall = wall
            return None
        if now_ns < max(pending.accepted.values()):
            return None
        self.pending = None
        return AcknowledgedCommand(
            pending.action, pending.sent_ns,
            max(pending.accepted[group] for group in TRAJECTORY_JOINTS if group != 'lift_controller'),
            max(pending.accepted['base'], pending.accepted['lift_controller']),
        )

    def acknowledgement_timeout(self):
        if self.pending is not None:
            missing = {*TRAJECTORY_JOINTS, 'base'} - self.pending.accepted.keys()
            if missing:
                return TimeoutError('Gazebo target was not confirmed by: ' + ', '.join(sorted(missing)))
        return TimeoutError('Timed out waiting for a Gazebo control acknowledgement')

    def stop_base(self):
        self.base_stop.publish(Twist())
