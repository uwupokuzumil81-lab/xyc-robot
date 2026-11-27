from itertools import permutations

import numpy as np
import pytest

from xyc.contracts import CAMERAS
from xyc_sim.common.scene import DEFAULT_SCENE
from xyc_sim.common.tasks import TASKS, scripted_task
from xyc_sim.common.tasks.stack import CUBE_SIDE_M, STACK_ORDER


mujoco = pytest.importorskip('mujoco')

from xyc_sim.mujoco.backend import MuJoCoRobot


@pytest.fixture
def robot():
    instance = MuJoCoRobot(DEFAULT_SCENE, 0)
    try:
        yield instance
    finally:
        instance.close()


def test_shared_assets_and_physical_controls(robot):
    assert [robot.model.camera(name).name for name in CAMERAS] == list(CAMERAS)
    assert robot.model.nu == 21
    initial = robot.state()
    action = robot.hold_action()
    action[0] += 12
    action[6] += 17
    action[14:] = [1., 1., 0., 0.]
    for _ in range(12):
        robot.apply(action)
    current = robot.state()
    assert len(current) == 18
    assert current[0] - initial[0] > 5 and current[6] - initial[6] > 5
    assert current[14] > initial[14] and current[15] > .05
    assert robot.data.body('base_link').xpos[0] > .03
    for name in CAMERAS:
        camera = robot.model.camera(name).id
        body = robot.model.cam_bodyid[camera]
        position = robot.data.xpos[body] + robot.data.xmat[body].reshape(3, 3) @ robot.model.cam_pos[camera]
        np.testing.assert_allclose(robot.data.cam_xpos[camera], position, atol=1e-9, rtol=0)


def test_blue_block_settles_inside_open_bowl(robot):
    bowl = robot.data.body('brown_bowl').xpos.copy()
    block = int(robot.model.joint('blue_block_free').qposadr[0])
    robot.data.qpos[block:block + 3] = bowl + [0., 0., .15]
    mujoco.mj_forward(robot.model, robot.data)
    still = robot.hold_action()
    for _ in range(30):
        robot.apply(still)
    offset = robot.data.body('blue_block').xpos - bowl
    assert np.linalg.norm(offset[:2]) < .02
    assert .015 < offset[2] < .04


@pytest.mark.parametrize(('seed', 'arm'), [(0, 'left'), (1, 'right')])
def test_shared_expert_grasps_and_places_in_mujoco(seed, arm):
    task = TASKS['pick_place']
    robot = MuJoCoRobot(DEFAULT_SCENE, seed)
    try:
        expert = task.create_expert(robot.description, robot.coordinates, lambda _message: None)
        for _ in range(task.episode_frames):
            scene = robot.tabletop_poses(task.objects)
            action = expert.action(robot.state(), robot.stamp_ns, scene)
            robot.apply(action)
            if expert.result is not None:
                break
        result = expert.result
        assert result is not None and result['success'] and result['arm'] == arm
        assert result['block_lifted_xyz_m'][2] - result['block_start_xyz_m'][2] > .045
        # Check the physical pose after another half second with the gripper open.
        for _ in range(robot.fps // 2):
            robot.apply(action)
        scene = robot.tabletop_poses(task.objects)
        offset = np.asarray(scene.positions['blue_block']) - scene.positions['brown_bowl']
        assert np.linalg.norm(offset[:2]) < .03
        assert .015 < offset[2] < .04
    finally:
        robot.close()


@pytest.mark.parametrize('order', list(permutations(STACK_ORDER)))
def test_three_equal_cubes_stack_after_vertical_left_arm_grasps(order):
    colors = [name.removesuffix('_block') for name in order]
    task = scripted_task('stack', ','.join(colors))
    assert task.instruction.endswith(', '.join(colors) + '.')
    seed = 710000
    robot = MuJoCoRobot('blue_block_stack', seed)
    try:
        cube_bodies = [robot.model.body(name).id for name in order]
        geom_bodies = robot.model.geom_bodyid
        for body in cube_bodies:
            collision = (geom_bodies == body) & (robot.model.geom_contype != 0)
            sizes = robot.model.geom_size[collision]
            assert sizes.shape == (1, 3)
            np.testing.assert_allclose(sizes[0] * 2, [CUBE_SIDE_M] * 3)

        expert = task.create_expert(robot.description, robot.coordinates, lambda _message: None)
        right_hold = robot.state()[7:14]
        descents = [[], []]
        for _ in range(task.episode_frames):
            index = len(expert.placements)
            stage = expert.stages[index]
            state = robot.state()
            if stage.path and stage.path[0].name == 'descend to cube':
                positions = robot.coordinates.positions(state[:14])
                q = [positions[name] for name in stage.kinematics.names]
                tcp, orientation, _ = stage.kinematics.forward(q)
                assert -orientation[2, 0] > .90
                descents[index].append(tcp)
            action = expert.action(state, robot.stamp_ns, robot.tabletop_poses(task.objects))
            assert action[7:14] == right_hold
            robot.apply(action)
            if expert.result is not None:
                break
        result = expert.result
        assert result is not None and result['success'] and result['arm'] == 'left'
        assert result['stack_order'] == list(order)
        assert set(result['initial_positions_xyz_m']) == set(order)
        for descent in descents:
            assert descent
            change = np.ptp(descent, axis=0)
            assert np.linalg.norm(change[:2]) < .003
            assert change[2] > .06

        for _ in range(robot.fps // 2):
            robot.apply(action)
        contacts = {frozenset((geom_bodies[contact.geom1], geom_bodies[contact.geom2]))
                    for contact in robot.data.contact}
        for lower, upper in zip(cube_bodies, cube_bodies[1:]):
            assert frozenset((lower, upper)) in contacts
    finally:
        robot.close()
