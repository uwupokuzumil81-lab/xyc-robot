"""Model-independent closed-loop inference for local simulation backends."""

from time import monotonic
import sys

from xyc.contracts import (
    ACTION_NAMES, ACTION_UNITS, CAMERAS, COMMAND_VALIDITY_S, STATE_NAMES, STATE_UNITS,
    check_mobile_action_scale,
)
from xyc.learning.checkpoint import load_checkpoint
from xyc.learning.inference_recording import InferenceRecorder
from xyc.paths import project_root
from xyc.runtime.policy_executor import PolicyExecutor
from xyc.runtime.policy_runner import PolicyRunner
from .robot import SIMULATION_SOURCES


def load_sim_policy(checkpoint, *, device, checkpoint_selection, steps, strategy, action_steps,
                    task, record, record_dir, record_video):
    if steps is not None and steps < 1:
        raise ValueError('--steps must be positive')
    if action_steps is not None and strategy != 'sync_chunk':
        raise ValueError('--action-steps requires --strategy sync_chunk')
    if not record and (record_dir is not None or record_video):
        raise ValueError('--no-record cannot be combined with a recording directory or video')
    adapter, manifest, path = load_checkpoint(checkpoint, device=device, selection=checkpoint_selection)
    schema, assets = adapter.schema, manifest['robot_assets']
    if assets.get('source') not in SIMULATION_SOURCES:
        raise ValueError(f'Expected a checkpoint from simulation backends: {", ".join(SIMULATION_SOURCES)}')
    if (not set(schema.cameras).issubset(CAMERAS) or tuple(schema.state_names) != STATE_NAMES
            or tuple(schema.state_units) != STATE_UNITS or tuple(schema.action_names) != ACTION_NAMES
            or tuple(schema.action_units) != ACTION_UNITS or schema.fps not in range(1, 31)):
        raise ValueError('Simulation deployment requires known robot cameras and a canonical 18-D schema at 1..30 FPS')
    check_mobile_action_scale(assets)
    if adapter.sample_spec(manifest['model_config'], schema).include_task and not (task and task.strip()):
        raise ValueError('This policy requires --task for live inference')
    preprocessor = getattr(adapter, 'live_batch', None)
    if preprocessor is None:
        raise ValueError(f'{manifest["policy"]} does not implement live observation preprocessing')
    return adapter, manifest, path, preprocessor


def run_sim_policy(runtime, policy, *, backend, steps, strategy, action_steps, task, device,
                   checkpoint_selection, record, record_dir, record_video):
    adapter, manifest, path, preprocessor = policy
    schema, assets = adapter.schema, manifest['robot_assets']
    recorder = None
    if record:
        options = dict(schema=schema, record_video=record_video, metadata={
            'mode': 'live_deployment', 'execution': backend, 'checkpoint': str(path),
            'policy': manifest['policy'], 'weights_sha256': manifest['weights_sha256'],
            'training_step': manifest['step'], 'robot_assets': assets, 'strategy': strategy, 'task': task,
            'device': str(device), 'checkpoint_selection': checkpoint_selection,
        })
        recorder = (InferenceRecorder(record_dir, **options) if record_dir is not None else
                    InferenceRecorder.create(project_root() / 'outputs/inference', **options))
        print(f'{backend} inference trace: {recorder.path}', flush=True)
    executor = None
    error = None
    completed = 0
    try:
        runner = PolicyRunner(adapter, strategy=strategy, recorder=recorder,
                              strategy_options={'action_steps': action_steps} if action_steps is not None else None)
        executor = PolicyExecutor(runner, runtime)
        warmup = not runner.asynchronous
        capture_timeout = 10.
        while steps is None or completed < steps:
            observation = runtime.capture(capture_timeout)
            capture_timeout = COMMAND_VALIDITY_S
            deadline = monotonic() + COMMAND_VALIDITY_S
            if task is not None:
                observation['task'] = task
            provenance = {key: value for key, value in observation.items() if key != 'images'}
            batch = preprocessor(observation)
            if warmup:
                latency = runner.warmup(batch, observation=provenance)
                print(f'{backend} policy warmed up in {latency:.3f}s', flush=True)
                warmup = False
                continue
            result = executor.step(batch, observation=provenance, deadline=deadline)
            if result is not None:
                completed += 1
                if completed == 1 or completed % int(schema.fps) == 0:
                    print(f'{backend} accepted {completed} policy command(s)', flush=True)
    except BaseException as exc:
        error = exc
        if recorder is not None:
            recorder.event('inference_error', error_type=type(exc).__name__, message=str(exc))
        raise
    finally:
        try:
            if executor is not None:
                executor.close(fault=error is not None)
                if recorder is not None and runtime.started:
                    recorder.event(f'{backend}_hold_confirmed')
        except Exception as exc:
            if error is None:
                error = exc
                raise
            print(f'{backend} stop not confirmed: {exc}', file=sys.stderr, flush=True)
            if recorder is not None:
                recorder.event('stop_unconfirmed', message=str(exc))
        finally:
            if recorder is not None:
                outcome = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed' if error else 'completed'
                recorder.close(outcome=outcome, reason=str(error) if error else None)
    return {'policy': manifest['policy'], 'checkpoint': str(path), 'frames': completed,
            'status': 'completed', 'execution': backend,
            'record_dir': str(recorder.path) if recorder is not None else None}
