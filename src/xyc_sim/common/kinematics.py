"""URDF forward and inverse kinematics shared by simulation and policy adapters."""

from xml.etree import ElementTree as ET

import numpy as np

from xyc_sim.common.robot import ARM_JOINTS, LIFT_JOINT


def rotation(axis, angle):
    x, y, z = axis
    cross = np.array(((0., -z, y), (z, 0., -x), (-y, x, 0.)))
    return np.eye(3) + np.sin(angle)[..., None, None] * cross + (1. - np.cos(angle))[..., None, None] * (cross @ cross)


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

    def __init__(self, description, side, base_position, lift, *, pitch=.20, frame='base_link'):
        self.names = ARM_JOINTS[:6] if side == 'left' else ARM_JOINTS[7:13]
        self.base_position, self.lift = base_position, lift
        self.orientation = rotation((0., 1., 0.), pitch) @ np.diag((1., -1., -1.))
        joints = ET.fromstring(description).findall('joint')
        by_child = {joint.find('child').get('link'): joint for joint in joints}
        self.chain = []
        limits = {}
        link = f'{side}_tcp'
        while link != frame:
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

    def forward(self, q, *, jacobian=True):
        q = np.asarray(q)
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
                orientation = orientation @ rotation(axis, q[..., index])
        if not jacobian:
            return position, orientation
        jacobian = np.vstack((np.cross(axes, position - pivots).T, np.asarray(axes).T))
        return position, orientation, jacobian

    def solve(self, target, start, *, orientation_target=None):
        desired = self.orientation if orientation_target is None else orientation_target
        q = np.clip(start, self.lower, self.upper)
        for _ in range(90):
            position, orientation, jacobian = self.forward(q)
            angular_error = .5 * np.cross(orientation.T, desired.T).sum(axis=0)
            error = np.r_[target - position, .14 * angular_error]
            if (np.linalg.norm(error) < .00015
                    and (orientation_target is None or np.linalg.norm(desired - orientation) < .0015)):
                return q
            jacobian[3:] *= .14
            step = np.linalg.solve(jacobian.T @ jacobian + np.eye(6) * .000025, jacobian.T @ error)
            q = np.clip(q + step / max(1., np.max(np.abs(step)) / .22), self.lower, self.upper)
        raise RuntimeError(f'No reachable TCP pose at {np.round(target, 3).tolist()}')
