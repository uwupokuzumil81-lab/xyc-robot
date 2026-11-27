"""Launch a fresh Gazebo and ROS recorder for each collection attempt."""

from contextlib import ExitStack, contextmanager
from functools import partial
import os
from pathlib import Path
from secrets import randbelow, token_hex
from shutil import which
import signal
import subprocess
import sys
from tempfile import mkdtemp
from time import monotonic, sleep

from xyc.locking import acquire_file_lock
from xyc.paths import project_root


def ros_environment(root):
    setup = root / 'ros_ws/install/local_setup.bash'
    if not setup.is_file():
        raise RuntimeError(f'Build the Gazebo ROS workspace in {root / "ros_ws"} before collecting')
    result = subprocess.run(['bash', '-c', 'source "$1" >&2 && env -0', 'xyc-gazebo', str(setup)],
                            capture_output=True)
    if result.returncode:
        raise RuntimeError(f'Unable to load Gazebo ROS setup {setup}: {os.fsdecode(result.stderr).strip()}')
    env = dict(os.fsdecode(entry).split('=', 1) for entry in result.stdout.split(b'\0') if entry)
    index_entry = 'share/ament_index/resource_index/packages/xyc_gazebo'
    prefix = next((Path(path).resolve() for path in env.get('AMENT_PREFIX_PATH', '').split(os.pathsep)
                   if path and (Path(path) / index_entry).is_file()), None)
    if (prefix is None or not prefix.is_relative_to(setup.parent.resolve())
            or not which('ros2', path=env.get('PATH', ''))):
        raise RuntimeError('Activate xyc and build the xyc_gazebo ROS package before collecting')
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(root / 'src'), env.get('PYTHONPATH'))))
    return env


def stop_process_group(process):
    for sig, grace in ((signal.SIGINT, 2.), (signal.SIGTERM, .5), (signal.SIGKILL, 0.)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        end = monotonic() + grace
        while monotonic() < end:
            process.poll()  # Reap the leader, if it stopped before its Gazebo child.
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                break
            sleep(.05)
    process.wait()


def run_attempt(seed, resume, *, scene, expert, data_dir, config, log_dir, env, stack_order):
    fps = str(config['fps'])
    sim_command = ['ros2', 'launch', 'xyc_gazebo', 'simulation.launch.py',
                   f'scene:={scene}', f'seed:={seed}', 'headless:=true', 'cameras:=true', f'camera_fps:={fps}']
    record_command = ['ros2', 'run', 'xyc_gazebo', 'record_episode', '--expert', expert, '--scene', scene,
                      '--dataset', config['dataset'], '--data-dir', str(data_dir), '--fps', fps,
                      '--episode-frames', str(config['episode_frames'])]
    if resume:
        record_command.append('--resume')
    if stack_order is not None:
        record_command.extend(('--stack-order', stack_order))
    sim_log = log_dir / f'seed-{seed}.log'
    with ExitStack() as stack:
        log = stack.enter_context(sim_log.open('w', encoding='utf-8'))
        simulation = subprocess.Popen(sim_command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                      start_new_session=True)
        stack.callback(stop_process_group, simulation)
        recorder = subprocess.Popen(record_command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        stack.callback(stop_process_group, recorder)
        deadline = monotonic() + 100.
        while recorder.poll() is None:
            if simulation.poll() is not None:
                print(f'Gazebo exited, see {sim_log}', file=sys.stderr, flush=True)
                return False
            if monotonic() > deadline:
                print(f'Capture timed out, see {sim_log}', file=sys.stderr, flush=True)
                return False
            sleep(.15)
        if recorder.returncode:
            print(f'Gazebo capture failed, see {sim_log}', file=sys.stderr, flush=True)
            return False
        return True


@contextmanager
def capture_attempts(scene, expert, data_dir, config, *, stack_order=None):
    root = project_root()
    env = ros_environment(root)
    runtime = root / '.runtime'
    runtime.mkdir(exist_ok=True)
    with ExitStack() as stack:
        for domain in range(20 + randbelow(60), 100):
            try:
                descriptor = acquire_file_lock(runtime / f'gazebo-batch-domain-{domain}.lock')
            except BlockingIOError:
                continue
            stack.callback(os.close, descriptor)
            break
        else:
            raise RuntimeError('No free local Gazebo collection domain')
        logs = Path(mkdtemp(prefix='xyc-gazebo-collect-'))
        env.update(GZ_PARTITION=f'xyc-gazebo-{token_hex(6)}', GZ_IP='127.0.0.1',
                   ROS_DOMAIN_ID=str(domain), ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST', ROS_LOG_DIR=str(logs))
        print(f'Gazebo logs: {logs}', file=sys.stderr, flush=True)
        yield partial(run_attempt, scene=scene, expert=expert, data_dir=data_dir,
                      config=config, log_dir=logs, env=env, stack_order=stack_order)
