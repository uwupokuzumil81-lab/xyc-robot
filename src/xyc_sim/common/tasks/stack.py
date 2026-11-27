"""Script two top-down grasps to build a three-cube stack with the left arm."""

import math

import numpy as np

from .pick_place import PickPlace, StablePlacement, Waypoint


STACK_ORDER = ('green_block', 'blue_block', 'orange_block')
CUBE_SIDE_M = .030


def stack_instruction(order):
    bottom, middle, top = (name.removesuffix('_block') for name in order)
    return f'Stack the cubes from bottom to top in this order: {bottom}, {middle}, {top}.'


class StackPlacement(PickPlace):
    target_result_key = 'support_xyz_m'
    placement_radius = .010
    placement_height = (.024, .036)
    carry_height = .065
    release_height = .048
    release_radius = .015
    minimum_release_height = .033
    pitch_degrees = 68

    def __init__(self, description, coordinates, report, block_name, target_name, *, bottom, retract):
        super().__init__(description, coordinates, report)
        self.block_name, self.target_name = block_name, target_name
        self.bottom = bottom
        self.retract = retract

    def prepare(self, scene, state, block, target):
        base_cube = scene.positions[self.bottom]
        if abs(block[2] - base_cube[2]) > .008 or np.linalg.norm(np.subtract(block[:2], target[:2])) < .045:
            raise RuntimeError(f'{self.block_name} must start on the table with clearance from the stack')
        q = self.prepare_arm(scene, state, block, 'left', pitch=math.radians(self.pitch_degrees))
        self.open_angle, self.closed_angle = -.48, .20
        self.path.append(Waypoint('open gripper', q, self.open_angle, .4))
        if self.retract:
            tcp = self.kinematics.forward(q)[0]
            q = self.kinematics.solve(tcp + (0., 0., .045), q)
            self.path.append(Waypoint('retract vertically from stack', q, self.open_angle, .75))

        # Calibrated offset from the cube center to the TCP at this wrist angle.
        grasp = np.asarray(block) + (.016, .014, -.012)
        descent = (('approach above cube', .070, 1.8), ('descend to cube', .040, .52),
                   ('descend to cube', .020, .52), ('descend to cube', 0., .52))
        for name, height, duration in descent:
            q = self.kinematics.solve(grasp + (0., 0., height), q)
            self.path.append(Waypoint(name, q, self.open_angle, duration))
        self.path.append(Waypoint('close gripper', q, self.closed_angle, .85))
        for height, duration in ((.035, .60), (.070, .72)):
            q = self.kinematics.solve(grasp + (0., 0., height), q)
            self.path.append(Waypoint('lift cube vertically', q, self.closed_angle, duration))
        self.path.append(Waypoint('verify pickup', q, self.closed_angle, .25))


class StackBlocks:
    def __init__(self, description, coordinates, report, *, order=STACK_ORDER):
        self.order = order
        self.stages = [
            StackPlacement(description, coordinates, report, block, support, bottom=order[0], retract=index > 0)
            for index, (support, block) in enumerate(zip(order, order[1:]))
        ]
        self.initial_positions = None
        self.right_hold = None
        self.placements = []
        self.lower_stack = StablePlacement(StackPlacement.placement_radius, StackPlacement.placement_height)
        self.result = None

    def action(self, state, now_ns, scene):
        if scene is None or abs(now_ns - scene.stamp_ns) > 200_000_000:
            return None
        if self.initial_positions is None:
            self.initial_positions = {name: list(scene.positions[name]) for name in self.order}
            self.right_hold = tuple(state[7:14])
        stage = self.stages[min(len(self.placements), len(self.stages) - 1)]
        action = stage.action(state, now_ns, scene)
        action[7:14] = self.right_hold
        if self.result is not None:
            return action
        bottom, middle, _ = (scene.positions[name] for name in self.order)
        lower_stable = self.lower_stack.update(middle, bottom, scene.stamp_ns)
        if stage.result is not None:
            self.placements.append({**stage.result, 'block': stage.block_name, 'support': stage.target_name})
            if len(self.placements) == len(self.stages):
                if not lower_stable:
                    raise RuntimeError('The lower two cubes did not stay stacked during the second placement')
                self.result = {'success': True, 'arm': 'left', 'stack_order': list(self.order),
                               'cube_side_m': CUBE_SIDE_M, 'tcp_pitch_degrees': StackPlacement.pitch_degrees,
                               'placements': self.placements,
                               'initial_positions_xyz_m': self.initial_positions,
                               'final_positions_xyz_m': {name: list(scene.positions[name]) for name in self.order}}
        return action
