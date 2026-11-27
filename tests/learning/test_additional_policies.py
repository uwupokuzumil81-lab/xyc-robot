"""Exercise new local architectures through shared LeRobot v3 and checkpoint entry points."""

import json

import pytest
import torch

from xyc.contracts import ACTION, CAMERAS, OBS_STATE
from xyc.learning.checkpoint import load_checkpoint
from xyc.learning.cli import main
from xyc.learning.dataset import EpisodeDataset
from xyc.learning.dataset_metadata import DatasetMetadata
from xyc.learning.registry import policy_adapter
from xyc.runtime.policy_runner import PolicyRunner

from test_act_integration import dataset_root  # noqa: F401


@pytest.mark.parametrize('name', ('openwam', 'fastwam', 'smolvla', 'sla'))
def test_policy_training_checkpoint_and_inference(name, dataset_root, tmp_path):
    if name == 'openwam':
        pytest.importorskip('ftfy')
        pytest.importorskip('omegaconf')
    elif name == 'fastwam':
        pytest.importorskip('diffusers')
    output = tmp_path / name
    config = 'openwam_recorded' if name == 'openwam' else name
    assert main(['smoke', '--config', f'config/train/{config}.yaml', '--dataset', str(dataset_root),
                 '--output', str(output)]) == 0
    adapter, manifest, _ = load_checkpoint(output, selection='best')
    assert manifest['policy'] == name
    assert manifest['step'] == 2
    assert json.loads((output / 'prediction.json').read_text())['shape'] == [4, 18]
    cameras = tuple(adapter.schema.cameras)
    assert set(cameras) <= set(CAMERAS)
    metadata = DatasetMetadata(dataset_root, cameras=cameras)
    spec = policy_adapter(name).sample_spec(manifest['model_config'], adapter.schema)
    data = EpisodeDataset(metadata, [0], spec=spec)
    try:
        batch = torch.utils.data.default_collate([data[0]])
        if name != 'sla':
            prepared = adapter.prepare(batch, training=True)
            torch.testing.assert_close(prepared[ACTION][..., -4:], batch[ACTION][..., -4:])
        assert adapter.validation_metrics(batch) == adapter.validation_metrics(batch)
        runner = PolicyRunner(adapter)
        try:
            action = runner.step(batch)
            assert action.shape == (1, 18) and torch.isfinite(action).all()
        finally:
            runner.close()
    finally:
        data.close()


def test_openwam_cannot_treat_joints_as_tcp(dataset_root):
    metadata = DatasetMetadata(dataset_root, cameras=('forward', 'wrist_left', 'wrist_right'))
    factory = policy_adapter('openwam')
    options = factory.training_options({'action_representation': 'alpha80'}, smoke=True)
    stats = metadata.statistics([0], factory.statistics_spec(options, metadata.schema))
    with pytest.raises(ValueError, match='calibrated TCP'):
        factory(options, metadata.schema, stats)


def test_openwam_alpha80_native_head_training_and_scatter_gather(dataset_root, tmp_path, monkeypatch):
    import shutil

    import pyarrow as pa
    import pyarrow.parquet as pq
    from safetensors.torch import save_model

    from xyc.models.openwam.alpha80 import ACTION_SLOTS, LIFT_DIRECTION_SLOT, LIFT_HEIGHT_SLOT, WIDTH
    from xyc.paths import project_root
    from xyc_sim.common.robot import SimCoordinates

    root = tmp_path / 'recording'
    shutil.copytree(dataset_root, root)
    assets_path = root / 'meta/robot.json'
    urdf = project_root() / 'ros_ws/src/xyc_description/urdf/alohamini2pro.urdf'
    coordinates = SimCoordinates(urdf.read_bytes(), source='mujoco')
    assets_path.write_text(json.dumps({**json.loads(assets_path.read_text()), **coordinates.assets}))
    for file in (root / 'data/chunk-000').glob('*.parquet'):
        rows = pq.read_table(file).to_pylist()
        for row in rows:
            frame = row['frame_index']
            row[OBS_STATE][:14] = [0., -15., 30., 16., 1., -13., 25.] * 2
            row[OBS_STATE][14:] = [.1, .075, -.15, .3]
            row[ACTION][:14] = row[OBS_STATE][:14].copy()
            row[ACTION][0] += frame
        pq.write_table(pa.Table.from_pylist(rows), file)

    pytest.importorskip('ftfy')
    pytest.importorskip('omegaconf')
    torch.set_num_threads(2)
    metadata = DatasetMetadata(root, cameras=('forward', 'wrist_left', 'wrist_right'))
    factory = policy_adapter('openwam')
    options = factory.training_options({'action_representation': 'alpha80'}, smoke=True)
    stats = factory.fit_statistics(options, metadata, [0])
    adapter = factory(options, metadata.schema, stats)
    action_encoder = adapter.policy.network.action_backbone.action_encoder
    assert action_encoder.in_features == WIDTH
    assert adapter.policy.network.action_backbone.action_decoder.out_features == WIDTH

    # Reload an 80-D model and confirm that its entire native projection survives.
    base = tmp_path / 'model.safetensors'
    save_model(adapter.policy.network, str(base))
    options['pretrained'] = str(base)
    reloaded = factory(options, metadata.schema, stats)
    torch.testing.assert_close(reloaded.policy.network.action_backbone.action_encoder.weight, action_encoder.weight)

    dataset = EpisodeDataset(metadata, [0], spec=factory.sample_spec(options, metadata.schema))
    try:
        batch = torch.utils.data.default_collate([dataset[1]])
        prepared = reloaded.prepare(batch, training=True)
        assert prepared[ACTION].shape == (1, 4, 80)
        assert (~prepared['action_is_pad']).sum().item() == 4 * len(ACTION_SLOTS)
        assert prepared[ACTION][0, 0, 9].item() == pytest.approx(-.5)
        torch.testing.assert_close(prepared[ACTION][..., [LIFT_DIRECTION_SLOT, 68, 69, 70]], batch[ACTION][..., 14:])
        assert prepared[ACTION][..., LIFT_HEIGHT_SLOT].count_nonzero() == 0

        loss, _ = reloaded.compute_loss(batch)
        loss.backward()
        assert torch.isfinite(loss)

        # A known reachable TCP chunk should produce the original canonical joint/base targets.
        monkeypatch.setattr(reloaded.policy, 'predict_action_chunk', lambda inputs: prepared[ACTION])
        result = reloaded.predict_chunk(batch)
        torch.testing.assert_close(result, batch[ACTION], atol=.2, rtol=0.)

        broken = prepared[ACTION].clone()
        broken[..., 3:9] = 0.
        monkeypatch.setattr(reloaded.policy, 'predict_action_chunk', lambda inputs: broken)
        with pytest.raises(ValueError, match='left TCP at step 1.*degenerate'):
            reloaded.predict_chunk(batch)
    finally:
        dataset.close()
