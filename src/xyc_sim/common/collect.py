"""Reset, retry and count committed simulations through a backend's attempt callback."""

import json
import os
from pathlib import Path
from secrets import randbits
import sys

from xyc.io import content_id
from xyc.locking import acquire_file_lock
from xyc.paths import project_root
from xyc.recording.config import checked_config
from .scene import load_scene


def collect_dataset(*, scene, expert, dataset, data_dir, fps, episodes, seed, resume, capture_attempts,
                    stack_order=None):
    from .tasks import DEFAULT_EXPERT, scripted_task

    load_scene(scene)
    expert = DEFAULT_EXPERT if expert is None else expert
    task = scripted_task(expert, stack_order)
    config = checked_config({'dataset': dataset, 'task': task.instruction, 'episode_frames': task.episode_frames,
                             'fps': fps, 'num_episodes': episodes, 'resume': resume})
    data_dir = Path(data_dir).expanduser().resolve()
    with capture_attempts(scene, expert, data_dir, config, stack_order=stack_order) as attempt:
        return collect_episodes(config, data_dir, seed, attempt)


def collect_episodes(config, data_dir, seed, run_attempt):
    """Run up to two attempts per requested episode, counting only dataset commits."""
    config = checked_config(config)
    episodes = config['num_episodes']
    if episodes < 1:
        raise ValueError('--episodes must be positive')
    data_dir = Path(data_dir).expanduser().resolve()
    root = (data_dir / config['dataset']).resolve()
    if not root.is_relative_to(data_dir):
        raise ValueError('Dataset path escaped data directory')
    info = root / 'meta' / 'info.json'
    runtime = project_root() / '.runtime'
    runtime.mkdir(exist_ok=True)
    lock = acquire_file_lock(runtime / f'sim-collect-{content_id(str(root))}.lock')
    try:
        if info.exists() and not config['resume']:
            raise ValueError('Dataset already exists; use --resume to append successful episodes')
        total = json.loads(info.read_text(encoding='utf-8'))['total_episodes'] if info.exists() else 0
        successes = 0
        first_seed = randbits(32) if seed is None else seed
        for attempt_seed in range(first_seed, first_seed + 2 * episodes):
            print(f'Attempt seed {attempt_seed} | {successes}/{episodes} committed', file=sys.stderr, flush=True)
            finished = run_attempt(attempt_seed, info.exists())
            committed = json.loads(info.read_text(encoding='utf-8'))['total_episodes'] if info.exists() else 0
            if committed == total + 1:
                total = committed
                successes += 1
                if successes == episodes:
                    return {'episodes': successes, 'total_episodes': total, 'path': str(root)}
            elif finished or committed != total or any(root.glob('.pending-*')):
                raise RuntimeError(f'Unexpected dataset commit state. Check {root}')
        raise RuntimeError(f'Only {successes}/{episodes} episodes succeeded after retries. Dataset: {root}')
    finally:
        os.close(lock)
