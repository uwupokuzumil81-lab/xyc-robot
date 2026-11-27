"""Generate an arm demonstration from the observed block and bowl poses."""

from collections import deque
from dataclasses import dataclass
import math
from xml.etree import ElementTree as ET

import numpy as np

from xyc_sim.common.robot import ARM_JOINTS, LIFT_JOINT


INSTRUCTION = 'Pick up the blue rectangular block and place it into the brown bowl.'


def rotation(axis, angle):
    x, y, z = axis
    cross = np.array(((0., -z, y), (z, 0., -x), (-y, x, 0.)))
    return np.eye(3) + math.sin(angle) * cross + (1. - math.cos(angle)) * (cross @ cross)


def origin(joint):
    element = joint.find('origin')
    if element is None:
        return np.zeros(3), np.eye(3)
    xyz = np.fromstring(element.get('xyz', '0 0 0'), sep=' ')
    rpy = np.fromstring(element.get('rpy', '0 0 0'), sep=' ')
    roll, pitch, yaw = (rotation(axis, angle) for axis, angle in zip(np.eye(3), rpy, strict=True))
    return xyz, yaw @ pitch @ roll


class ArmKinematics:
    """URDF TCP pose and geometric Jacobian, with the base and lift held fixed."""

    def __init__(self, description, side, base_position, lift, *, pitch=.20):
        self.names = ARM_JOINTS[:6] if side == 'left' else ARM_JOINTS[7:13]
        self.base_position, self.lift = base_position, lift
        self.orientation = rotation((0., 1., 0.), pitch) @ np.diag((1., -1., -1.))
        joints = ET.fromstring(description).findall('joint')
        by_child = {joint.find('child').get('link'): joint for joint in joints}
        self.chain = []
        limits = {}
        link = f'{side}_tcp'
        while link != 'base_link':
            joint = by_child[link]
            name = joint.get('name')
            axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ') if name in self.names else None
            self.chain.append((name, *origin(joint), axis))
            if axis is not None:
                limit = joint.find('limit')
                limits[name] = tuple(float(limit.get(bound)) for bound in ('lower', 'upper'))
            link = joint.find('parent').get('link')
        self.chain.reverse()
        self.lower, self.upper = np.asarray([limits[name] for name in self.names]).T

    def forward(self, q):
        position, orientation = np.asarray(self.base_position), np.eye(3)
        pivots, axes = [], []
        for name, translation, fixed_rotation, axis in self.chain:
            position = position + orientation @ translation
            orientation = orientation @ fixed_rotation
            if name == LIFT_JOINT:
                position = position + orientation[:, 2] * self.lift
            if axis is not None:
                index = len(axes)
                pivots.append(position)
                axes.append(orientation @ axis)
                orientation = orientation @ rotation(axis, q[index])
        jacobian = np.vstack((np.cross(axes, position - pivots).T, np.asarray(axes).T))
        return position, orientation, jacobian

    def solve(self, target, start):
        q = np.clip(start, self.lower, self.upper)
        for _ in range(90):
            position, orientation, jacobian = self.forward(q)
            angular_error = .5 * np.cross(orientation.T, self.orientation.T).sum(axis=0)
            error = np.r_[target - position, .14 * angular_error]
            if np.linalg.norm(error) < .00015:
                return q
            jacobian[3:] *= .14
            step = np.linalg.solve(jacobian.T @ jacobian + np.eye(6) * .000025, jacobian.T @ error)
            q = np.clip(q + step / max(1., np.max(np.abs(step)) / .22), self.lower, self.upper)
        raise RuntimeError(f'No reachable pick-and-place pose at {np.round(target, 3).tolist()}')


@dataclass(frozen=True)
class Waypoint:
    name: str
    joints: np.ndarray
    gripper: float
    duration: float


class StablePlacement:
    """Require the block to stay inside the destination volume for 0.4 seconds."""

    def __init__(self, radius, height_range):
        self.radius, self.height_range = radius, height_range
        self.reference = None
        self.stable_since_ns = None

    def update(self, block_position, target_position, stamp_ns):
        block = np.asarray(block_position)
        relative = block - target_position
        low, high = self.height_range
        if np.linalg.norm(relative[:2]) >= self.radius or not low <= relative[2] <= high:
            self.reference = self.stable_since_ns = None
            return False
        if self.reference is None or np.linalg.norm(self.reference - block) > .002:
            self.reference, self.stable_since_ns = block, stamp_ns
        return stamp_ns - self.stable_since_ns >= 400_000_000


class PickPlace:
    """Run a single demonstration and verify pickup and a settled release."""

    block_name = 'blue_block'
    target_name = 'brown_bowl'
    target_result_key = 'bowl_xyz_m'
    table_offset = 0.
    placement_radius = .045
    placement_height = (.014, .047)
    carry_height = .115
    release_height = carry_height
    release_radius = .03
    minimum_release_height = .075

    def __init__(self, description, coordinates, report):
        self.description, self.coordinates, self.report = description, coordinates, report
        self.path = deque()
        self.kinematics = None
        self.started_ns = None
        self.result = None
        self.placement = StablePlacement(self.placement_radius, self.placement_height)

    def prepare(self, scene, state, block, target):
        table = target[2] + self.table_offset
        if not .006 < block[2] - table < .018 or abs(block[1] - target[1]) < .10:
            raise RuntimeError('Start each demonstration with the block on the table beside its destination')
        side = 'left' if block[1] > target[1] else 'right'
        q = self.prepare_arm(scene, state, block, side)
        self.open_angle, self.closed_angle = -.47, .10
        self.path.append(Waypoint('open gripper', q, self.open_angle, .65))
        x, y = block[0] + .025, block[1] + .009
        for stage, z, duration in (('approach above block', .115, 1.70), ('lower wrist', .075, .70),
                                   ('align fingers', .040, .65), ('reach block', .017, .68)):
            q = self.kinematics.solve(np.array((x, y, table + z)), q)
            self.path.append(Waypoint(stage, q, self.open_angle, duration))
        self.path.append(Waypoint('close gripper', q, self.closed_angle, .95))
        q = self.kinematics.solve(np.array((x, y, table + .105)), q)
        self.path.append(Waypoint('lift block', q, self.closed_angle, 1.60))
        self.path.append(Waypoint('verify pickup', q, self.closed_angle, .35))

    def prepare_arm(self, scene, state, block, side, *, pitch=.20):
        base = scene.positions['base_link']
        if math.hypot(*base[:2]) > .005 or abs(state[14] + self.coordinates.lift_min) > .005:
            raise RuntimeError('The scripted capture expects the starting base and lift pose')
        self.side = side
        self.initial = block
        self.kinematics = ArmKinematics(self.description, self.side, base,
                                        state[14] + self.coordinates.lift_min, pitch=pitch)
        self.rest = self.coordinates.positions(state[:14])
        self.gripper = f'{self.side}_gripper'
        self.previous = Waypoint('initial pose', np.array([self.rest[name] for name in self.kinematics.names]),
                                 self.rest[self.gripper], 0.)
        self.report(f'{self.side} arm selected; {self.block_name} starts at {block}')
        return self.previous.joints

    def transfer(self, block, destination, state):
        if block[2] - self.initial[2] < .045:
            raise RuntimeError(f'{self.block_name} lost before transfer at {block}')
        angles = self.coordinates.positions(state[:14])
        actual = [angles[name] for name in self.kinematics.names]
        tcp, _, _ = self.kinematics.forward(actual)
        offset = np.asarray(block) - tcp
        self.lifted = block
        target = np.asarray(destination) + (0., 0., self.carry_height) - offset
        q = self.kinematics.solve(target, self.previous.joints)
        self.path.append(Waypoint('carry above destination', q, self.closed_angle, 1.75))
        if self.release_height < self.carry_height:
            release = np.asarray(destination) + (0., 0., self.release_height) - offset
            q = self.kinematics.solve(release, q)
            self.path.append(Waypoint('lower block to placement height', q, self.closed_angle, .9))
        self.path.append(Waypoint('verify release pose', q, self.closed_angle, .35))
        self.path.append(Waypoint('open above destination', q, self.open_angle, .52))
        self.path.append(Waypoint('wait for block to settle', q, self.open_angle, 1.40))

    def check_placement(self, block, target, stamp_ns):
        if self.placement.update(block, target, stamp_ns):
            self.result = {'success': True, 'arm': self.side, 'grasp': 'physical_finger_contact',
                           'block_start_xyz_m': list(self.initial), 'block_lifted_xyz_m': list(self.lifted),
                           'block_final_xyz_m': list(block), self.target_result_key: list(target)}

    def action(self, state, now_ns, scene):
        if scene is None or abs(now_ns - scene.stamp_ns) > 200_000_000:
            return None
        block, target = scene.positions[self.block_name], scene.positions[self.target_name]
        if self.kinematics is None:
            self.prepare(scene, state, block, target)
        waypoint = self.path[0]
        if self.started_ns is None:
            self.started_ns = now_ns
            self.report(waypoint.name)
        fraction = min(1., (now_ns - self.started_ns) / (1e9 * waypoint.duration))
        ease = fraction * fraction * (3. - 2. * fraction)
        q = self.previous.joints + ease * (waypoint.joints - self.previous.joints)
        gripper = self.previous.gripper + ease * (waypoint.gripper - self.previous.gripper)
        if waypoint.name == 'wait for block to settle':
            self.check_placement(block, target, scene.stamp_ns)
            if self.result is None and fraction >= 1.:
                raise RuntimeError(f'{self.block_name} did not settle at {self.target_name}: {block}')
        elif fraction >= 1.:
            self.previous = self.path.popleft()
            self.started_ns = None
            if waypoint.name == 'verify pickup':
                self.transfer(block, target, state)
            if waypoint.name == 'verify release pose':
                relative = np.asarray(block) - target
                if np.linalg.norm(relative[:2]) > self.release_radius or relative[2] < self.minimum_release_height:
                    raise RuntimeError(f'Block is not held above {self.target_name}: {block}')
        positions = {**self.rest, **dict(zip(self.kinematics.names, q.tolist(), strict=True)), self.gripper: gripper}
        return [*self.coordinates.normalized_arms(positions), 0., 0., 0., 0.]
