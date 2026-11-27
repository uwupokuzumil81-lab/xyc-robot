"""Robot coordinates and camera mounts shared by simulation backends."""

import math
from xml.etree import ElementTree as ET

from xyc.contracts import (
    ACTION_UNITS, ARM_NAMES, SIDES, STATE_UNITS, checked_action, mobile_action_metadata, physical_mobile_action,
)
from xyc.io import content_id
from xyc.robot.base_kinematics import OmniGeometry
from xyc.robot.profile import robot_profile

ARM_JOINTS = tuple(name.removeprefix('arm_') + ('_joint' if name.endswith('_wrist_yaw') else '')
                   for name in ARM_NAMES)
LIFT_JOINT = 'vertical_move'
PLANAR_JOINTS = ('base_slide_x', 'base_slide_y', 'base_heading')
PLANAR_AXES = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
WHEEL_JOINTS = tuple(f'wheel{i}_joint' for i in (1, 2, 3))
SIMULATION_SOURCES = ('gazebo', 'mujoco')
BASE_Z = .01
CAMERA_HFOV = 1.3962634
CAMERA_MOUNTS = {
    'forward': ('front_camera', .020, 0.),
    'chest': ('chest_camera', .019, 0.),
    'wrist_left': ('left_camera', .021, math.pi / 2),
    'wrist_right': ('right_camera', .021, math.pi / 2),
}


def simulation_geometry(wheel_limit):
    geometry = robot_profile().geometry
    return OmniGeometry(
        geometry['wheel_radius_m'], geometry['base_radius_m'],
        tuple(map(math.radians, geometry['wheel_angles_deg'])),
        tuple(geometry['wheel_signs']), wheel_limit,
    ).validate()


def joint_velocity_limits(robot, names):
    limits = {}
    for name in names:
        element = robot.find(f'./joint[@name="{name}"]/limit')
        velocity = float(element.get('velocity', 'nan')) if element is not None else math.nan
        if not math.isfinite(velocity) or velocity <= 0.:
            raise ValueError(f'Missing or invalid simulation velocity limit: {name}')
        limits[name] = velocity
    return limits


def rotate_xy(x, y, heading):
    c, s = math.cos(heading), math.sin(heading)
    return c * x - s * y, s * x + c * y


def base_velocity_targets(geometry, heading, vx, vy, yaw):
    """Convert bounded body-frame speeds to planar joints and wheel targets."""
    return [*rotate_xy(vx, vy, heading), yaw, *geometry.body_to_wheels(vx, vy, yaw)]


class SimCoordinates:
    def __init__(self, robot_description, *, source='gazebo'):
        robot = ET.fromstring(robot_description)

        def limits(name):
            element = robot.find(f'./joint[@name="{name}"]/limit')
            if element is None:
                raise ValueError(f'Missing simulation joint limits: {name}')
            lower, upper = (float(element.get(key, 'nan')) for key in ('lower', 'upper'))
            if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
                raise ValueError(f'Invalid simulation joint limits: {name}')
            return lower, upper

        self.lift_min, self.lift_max = limits(LIFT_JOINT)
        self.arm_ranges = {}
        for logical, joint in zip(ARM_NAMES, ARM_JOINTS, strict=True):
            lower, upper = limits(joint)
            gripper = logical.endswith('_gripper')
            # The gripper opens towards decreasing URDF joint angles.
            self.arm_ranges[joint] = (upper, lower, 0.) if gripper else (lower, upper, -100.)
        arm_documents = [
            {'source': source, 'arm': side, 'joints': {
                logical: {'joint': joint, 'angle_at_min_rad': self.arm_ranges[joint][0],
                          'angle_at_max_rad': self.arm_ranges[joint][1],
                          'normalized_min': self.arm_ranges[joint][2], 'normalized_max': 100.}
                for logical, joint in zip(ARM_NAMES, ARM_JOINTS, strict=True)
                if logical.startswith(f'arm_{side}_')
            }} for side in SIDES
        ]
        self.ids = [content_id(document) for document in arm_documents]
        self.assets = {'source': source, 'coordinate_frame': 'base_link',
                       'state_units': list(STATE_UNITS), 'action_units': list(ACTION_UNITS),
                       'mobile_action_scale': mobile_action_metadata(),
                       'camera_time_semantics': (
                           'Gazebo camera sensor samples on the simulation clock' if source == 'gazebo'
                           else 'MuJoCo cameras rendered from one physics state'),
                       'simulation_arm_coordinates': arm_documents,
                       'simulation_lift_limits_m': [self.lift_min, self.lift_max]}

    def check_assets(self, assets):
        expected = self.assets['simulation_arm_coordinates']
        recorded = assets.get('simulation_arm_coordinates')
        if assets.get('source') not in SIMULATION_SOURCES or recorded != [
                {**arm, 'source': assets.get('source')} for arm in expected]:
            raise ValueError('Checkpoint and simulator disagree on the arm coordinate map')
        if assets.get('simulation_lift_limits_m') != self.assets['simulation_lift_limits_m']:
            raise ValueError('Checkpoint and simulator disagree on lift limits')

    def positions(self, action):
        return {name: start + (end - start) * ((value - low) / (100. - low))
                for (name, (start, end, low)), value in zip(self.arm_ranges.items(), action, strict=True)}

    def action_targets(self, action, *, lift_position, lift_goal, lift_direction, interval):
        action = checked_action(action)
        positions = self.positions(action[:14])
        lift, vx, vy, yaw = physical_mobile_action(action[14:])
        if not lift or lift != lift_direction:
            lift_goal = lift_position
        positions[LIFT_JOINT] = max(self.lift_min, min(self.lift_max, lift_goal + lift * interval))
        return positions, lift, (vx, vy, yaw)

    def normalized_arms(self, positions):
        arms = []
        for name, (start, end, low) in self.arm_ranges.items():
            fraction = (positions[name] - start) / (end - start)
            arms.append(low + min(1., max(0., fraction)) * (100. - low))
        return arms

    def state(self, positions, velocities):
        x, y, yaw = PLANAR_JOINTS
        vx, vy = rotate_xy(velocities[x], velocities[y], -positions[yaw])
        height = max(self.lift_min, min(self.lift_max, positions[LIFT_JOINT])) - self.lift_min
        return self.normalized_arms(positions), [height, vx, vy, velocities[yaw]]
