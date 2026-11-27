"""MuJoCo preview, command capture and policy entry points."""

from contextlib import ExitStack, nullcontext
import sys
from time import monotonic, sleep

from xyc.contracts import CAMERAS, checked_action
from xyc.recording.alignment import Capture
from xyc.recording.config import checked_config
from ..common.recording import EpisodeUnsuccessful, finish_episode, open_episode
from ..common.tasks import scripted_task
from .backend import MuJoCoRobot


def _open_robot(stack, scene, seed, fps, viewer):
    robot = MuJoCoRobot(scene, seed, fps=fps)
    stack.callback(robot.close)
    stack.callback(robot.stop)
    if viewer:
        from mujoco import viewer as ui
        robot.viewer = stack.enter_context(ui.launch_passive(robot.model, robot.data))
        with robot.viewer.lock():
            robot.viewer.cam.lookat[:] = [.25, 0., .65]
            robot.viewer.cam.distance = 1.65
            robot.viewer.cam.azimuth = 135
            robot.viewer.cam.elevation = -24
    return robot


def deploy(checkpoint, *, scene, seed, viewer, **options):
    from ..common.deploy import load_sim_policy, run_sim_policy

    policy = load_sim_policy(checkpoint, **options)
    adapter, manifest, _, _ = policy
    with ExitStack() as stack:
        robot = _open_robot(stack, scene, seed, adapter.schema.fps, viewer)
        robot.coordinates.check_assets(manifest['robot_assets'])
        return run_sim_policy(robot, policy, backend='mujoco', **options)


def _step(robot, index, action, writer, observation):
    robot.apply(action)
    if observation is not None:
        stamp = observation.end_ns
        writer.add(Capture(
            observation.stamp_ns, observation.images, observation.state, tuple(action),
            observation.state_stamps_ns, (stamp,) * 18, observation.calibration_ids,
            observation.sessions, observation.camera_skew_s, (stamp,) * 18,
            (robot.stamp_ns,) * 18, index, index,
        ))


def simulate(*, scene, seed, viewer, fps, steps, action, dataset, data_dir, task, resume, expert=None,
             stack_order=None):
    scripted = scripted_task(expert, stack_order)
    if scripted is not None and action is not None:
        raise ValueError('Select an --expert or a fixed --action')
    if expert == 'stack' and task is not None and task != scripted.instruction:
        raise ValueError('Use --stack-order to set the stack task instruction')
    if scripted and dataset is not None and task is None:
        task = scripted.instruction
    if steps is None:
        if scripted is not None:
            steps = scripted.episode_frames
        elif dataset is not None:
            steps = 60
        else:
            steps = 0 if viewer else 1
    if steps < 0 or (steps == 0 and (not viewer or dataset is not None or scripted is not None)):
        raise ValueError('Zero steps is only supported for the interactive preview')
    if dataset is not None and (steps < 2 or not task or not task.strip()):
        raise ValueError('Recording requires a task and at least two simulation steps')
    if dataset is None and (task is not None or resume):
        raise ValueError('--task and --resume require --dataset in simulate')
    action = checked_action(action) if action is not None else None
    config = None
    if dataset is not None:
        config = checked_config({'dataset': dataset, 'fps': fps, 'task': task,
                                 'resume': resume, 'episode_frames': steps})
    return _simulate(scene, seed, viewer, fps, steps, action, data_dir, config, scripted)


def capture_attempts(scene, expert, data_dir, config, *, stack_order=None):
    scripted = scripted_task(expert, stack_order)

    def run_attempt(attempt_seed, append):
        try:
            _simulate(scene, attempt_seed, False, config['fps'], config['episode_frames'], None, data_dir,
                      {**config, 'resume': append}, scripted)
        except EpisodeUnsuccessful as exc:
            print(f'MuJoCo seed {attempt_seed}: {exc}', file=sys.stderr, flush=True)
            return False
        return True

    return nullcontext(run_attempt)


def _simulate(scene, seed, viewer, fps, steps, action, data_dir, config, scripted):
    with ExitStack() as stack:
        robot = _open_robot(stack, scene, seed, fps, viewer)
        policy = (scripted.create_expert(robot.description, robot.coordinates,
                  lambda text: print(text, file=sys.stderr, flush=True)) if scripted else None)
        writer = stack.enter_context(open_episode(data_dir, config, robot)) if config is not None else None
        state_before = robot.state()
        preview = robot.observe()
        count = 0
        while (not steps or count < steps) and (robot.viewer is None or robot.viewer.is_running()):
            started = monotonic()
            observation = robot.observe() if writer is not None else None
            target = action
            if policy is not None:
                state = observation.state if observation is not None else robot.state()
                scene_poses = robot.tabletop_poses(scripted.objects)
                try:
                    target = policy.action(state, robot.stamp_ns, scene_poses)
                except RuntimeError as exc:
                    raise EpisodeUnsuccessful(str(exc)) from exc
            if target is None:
                target = robot.hold_action()
            _step(robot, count + 1, target, writer, observation)
            count += 1
            if policy is not None and policy.result is not None:
                break
            if viewer and (delay := 1. / fps - (monotonic() - started)) > 0:
                sleep(delay)
        outcome, recording = finish_episode(writer if count >= 2 else None, policy)
        return {'execution': 'mujoco', 'scene': scene, 'seed': seed, 'frames': count,
                'actuators': robot.model.nu, 'cameras': dict(zip(CAMERAS, [len(f.jpeg) for f in preview.images])),
                'state_before': state_before, 'state_after': robot.state(),
                'outcome': outcome, 'recording': recording}
