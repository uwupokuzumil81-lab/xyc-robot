"""OpenWAM α action coordinates for the calibrated simulation URDF."""

import hashlib

import numpy as np

from xyc.contracts import (
    ACTION_NAMES, ACTION_UNITS, MOBILE_ACTION_SCALE, SIDES, STATE_NAMES, STATE_UNITS,
    check_mobile_action_scale, mobile_action_metadata,
)
from xyc.paths import project_root
from xyc_sim.common.kinematics import ArmKinematics
from xyc_sim.common.robot import ARM_JOINTS, SIMULATION_SOURCES, SimCoordinates


WIDTH = 80
ARM_STARTS = (0, 34)
POSITION_SLOTS = (0, 1, 2, 34, 35, 36)
# α reserves 68:80. These five slots are the XYC embodiment's own definitions.
BASE_SLOTS = (68, 69, 70)
LIFT_DIRECTION_SLOT = 71
LIFT_HEIGHT_SLOT = 72
ACTION_SLOTS = (*range(10), *range(34, 44), *BASE_SLOTS, LIFT_DIRECTION_SLOT)
STATE_SLOTS = (*range(10), *range(34, 44), *BASE_SLOTS, LIFT_HEIGHT_SLOT)
BASE_SPEED = np.asarray(MOBILE_ACTION_SCALE[1:])
FRAME = 'vertical_link'


class Alpha80Coordinates:
    """Scatter robot observations and targets, and gather native predictions via IK."""

    def __init__(self, schema, assets, *, saved=None):
        if (schema.state_names != STATE_NAMES or schema.action_names != ACTION_NAMES
                or schema.state_units != STATE_UNITS or schema.action_units != ACTION_UNITS):
            raise ValueError('OpenWAM alpha80 requires the canonical XYC state and action schema')
        source = assets.get('source')
        if source not in SIMULATION_SOURCES:
            raise ValueError('OpenWAM alpha80 requires calibrated TCP transforms; currently use a simulation dataset')
        path = project_root() / 'ros_ws/src/xyc_description/urdf/alohamini2pro.urdf'
        description = path.read_bytes()
        coordinates = SimCoordinates(description, source=source)
        coordinates.check_assets(assets)
        check_mobile_action_scale(assets)
        self.geometry = {
            'source': source,
            'simulation_arm_coordinates': coordinates.assets['simulation_arm_coordinates'],
            'simulation_lift_limits_m': [coordinates.lift_min, coordinates.lift_max],
            'mobile_action_scale': mobile_action_metadata(),
            'frame': FRAME,
            'urdf_sha256': hashlib.sha256(description).hexdigest(),
        }
        if saved is not None and saved != self.geometry:
            raise ValueError('OpenWAM alpha80 checkpoint geometry differs from the installed URDF')
        self.arms = tuple(ArmKinematics(description, side, (0., 0., 0.), 0., frame=FRAME) for side in SIDES)
        ranges = np.asarray([coordinates.arm_ranges[name] for name in ARM_JOINTS])
        self.offset = ranges[:, 0]
        self.zero = ranges[:, 2]
        self.scale = (ranges[:, 1] - self.offset) / (100. - self.zero)

    def encode(self, values, *, state):
        values = np.asarray(values, dtype=np.float64)
        if values.shape[-1] != 18 or not np.isfinite(values).all():
            raise ValueError('OpenWAM alpha80 needs 18 finite XYC coordinates')
        if (np.any(values[..., :14] < self.zero - 1e-4) or np.any(values[..., :14] > 100.0001)):
            raise ValueError('OpenWAM alpha80 joint coordinate outside the calibrated range')
        native = np.zeros((*values.shape[:-1], WIDTH), dtype=np.float32)
        q = self.offset + (values[..., :14] - self.zero) * self.scale
        for index, (arm, slot) in enumerate(zip(self.arms, ARM_STARTS, strict=True)):
            start = 7 * index
            xyz, rotation = arm.forward(q[..., start:start + 6], jacobian=False)
            native[..., slot:slot + 3] = xyz
            # The upstream ordering is the first two matrix columns, consecutively.
            native[..., slot + 3:slot + 9] = rotation[..., :, :2].swapaxes(-1, -2).reshape(*xyz.shape[:-1], 6)
            native[..., slot + 9] = values[..., start + 6] / 50. - 1.
        native[..., BASE_SLOTS] = values[..., 15:] / BASE_SPEED if state else values[..., 15:]
        native[..., LIFT_HEIGHT_SLOT if state else LIFT_DIRECTION_SLOT] = values[..., 14]
        return native

    def decode(self, native, state):
        native, state = np.asarray(native), np.asarray(state)
        if native.ndim != 3 or native.shape[-1] != WIDTH or state.shape != (len(native), 18):
            raise ValueError('OpenWAM alpha80 requires one measured state per action chunk')
        if not np.isfinite(native).all() or not np.isfinite(state).all():
            raise ValueError('OpenWAM alpha80 received non-finite coordinates')
        actions = np.zeros((*native.shape[:-1], 18), dtype=np.float32)
        actions[..., 14], actions[..., 15:] = native[..., LIFT_DIRECTION_SLOT], native[..., BASE_SLOTS]
        for sample, (chunk, measured) in enumerate(zip(native, state, strict=True)):
            initial = self.offset + (measured[:14] - self.zero) * self.scale
            for index, (arm, slot) in enumerate(zip(self.arms, ARM_STARTS, strict=True)):
                start = 7 * index
                joints = slice(start, start + 6)
                seed = initial[joints]
                for step, target in enumerate(chunk):
                    try:
                        rotation = rotation_from_columns(target[slot + 3:slot + 9])
                        seed = arm.solve(target[slot:slot + 3], seed, orientation_target=rotation)
                    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                        raise ValueError(f'OpenWAM alpha80 {SIDES[index]} TCP at step {step + 1}: {exc}') from exc
                    actions[sample, step, joints] = self.zero[joints] + (
                        seed - self.offset[joints]) / self.scale[joints]
                actions[sample, :, start + 6] = (chunk[:, slot + 9] + 1.) * 50.
        return actions


def rotation_from_columns(values):
    first, second = np.asarray(values).reshape(2, 3)
    norm = np.linalg.norm(first)
    if norm < 1e-6:
        raise ValueError('degenerate first rotation column')
    first = first / norm
    second = second - np.dot(first, second) * first
    norm = np.linalg.norm(second)
    if norm < 1e-6:
        raise ValueError('degenerate second rotation column')
    second = second / norm
    return np.column_stack((first, second, np.cross(first, second)))
