from contextlib import contextmanager
import json
from types import SimpleNamespace

import pytest

from xyc_sim.common import collect
from xyc_sim.common.recording import EpisodeUnsuccessful, finish_episode
from xyc_sim.common.tasks import scripted_task


@pytest.mark.parametrize('order', ['green,green,orange', 'blue,orange', 'blue,orange,red'])
def test_stack_order_requires_all_three_colors(order):
    with pytest.raises(ValueError, match='once each'):
        scripted_task('stack', order)


@pytest.mark.parametrize('backend', ['gazebo', 'mujoco'])
def test_collect_command_selects_the_requested_backend(backend, tmp_path, monkeypatch, capsys):
    from xyc.learning import cli
    from xyc_sim.gazebo import collect as gazebo

    monkeypatch.setattr(collect, 'project_root', lambda: tmp_path)

    @contextmanager
    def capture_attempts(scene, expert, data_dir, config, *, stack_order):
        assert (scene, expert, data_dir) == ('blue_block_brown_bowl', 'pick_place', tmp_path)
        assert stack_order is None
        assert config['fps'] == 30 and config['num_episodes'] == 1

        def attempt(seed, resume):
            assert (seed, resume) == (0, False)
            info = data_dir / config['dataset'] / 'meta' / 'info.json'
            info.parent.mkdir(parents=True)
            info.write_text(json.dumps({'total_episodes': 1}))
            return True

        yield attempt

    def unexpected(*_args):
        pytest.fail('The unselected simulator was initialized')

    monkeypatch.setattr(gazebo, 'capture_attempts', capture_attempts if backend == 'gazebo' else unexpected)
    monkeypatch.setattr(cli, 'mujoco_entry', (
        lambda _viewer: SimpleNamespace(capture_attempts=capture_attempts)) if backend == 'mujoco' else unexpected)
    assert cli.main(['collect', '--backend', backend, '--dataset', 'demo', '--data-dir', str(tmp_path),
                     '--seed', '0']) == 0
    assert json.loads(capsys.readouterr().out) == {
        'execution': backend, 'episodes': 1, 'total_episodes': 1, 'path': str(tmp_path / 'demo'),
    }


def test_collection_retries_and_counts_committed_episodes(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, 'project_root', lambda: tmp_path)
    root = tmp_path / 'datasets' / 'xyc/demo'
    info = root / 'meta' / 'info.json'
    attempts = []

    def attempt(seed, resume):
        attempts.append((seed, resume))
        if seed == 7:
            info.parent.mkdir(parents=True)
            info.write_text(json.dumps({'total_episodes': 0}))
            return False
        info.write_text(json.dumps({'total_episodes': seed - 7}))
        return True

    config = {'dataset': 'xyc/demo', 'task': 'Move the block.', 'num_episodes': 2}
    result = collect.collect_episodes(config, tmp_path / 'datasets', 7, attempt)
    assert attempts == [(7, False), (8, True), (9, True)]
    assert result == {'episodes': 2, 'total_episodes': 2, 'path': str(root)}


def test_collection_retains_pending_commit_and_stops_retrying(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, 'project_root', lambda: tmp_path)
    pending = tmp_path / 'demo' / '.pending-episode'

    def attempt(seed, _resume):
        assert seed == 0
        pending.mkdir(parents=True)
        return False

    config = {'dataset': 'demo', 'task': 'Move the block.', 'num_episodes': 1}
    with pytest.raises(RuntimeError, match='Unexpected dataset commit state'):
        collect.collect_episodes(config, tmp_path, 0, attempt)
    assert pending.is_dir()


@pytest.mark.parametrize(('outcome', 'confirmed'), [(None, True), ({'success': True}, False)])
def test_scripted_episode_requires_task_success_and_confirmed_final_command(outcome, confirmed):
    def save(**_options):
        pytest.fail('An incomplete scripted episode reached the writer commit')

    with pytest.raises(EpisodeUnsuccessful, match='before confirmed success'):
        finish_episode(SimpleNamespace(save=save), SimpleNamespace(result=outcome), confirmed=confirmed)
