"""Common XYC preparation for policies trained on named robot coordinates."""

from copy import deepcopy
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn

from xyc.contracts import ACTION, OBS_IMAGES, OBS_STATE
from xyc.learning.data_spec import MetricValue, StatisticsSpec, ValidationSpec
from xyc.learning.dataset import live_observation_batch
from xyc.runtime.strategies.base import ChunkExecutionSpec


def robot_features(schema):
    inputs = {f'{OBS_IMAGES}.{camera}': {'type': 'VISUAL', 'shape': (3, 480, 640)}
              for camera in schema.cameras}
    inputs[OBS_STATE] = {'type': 'STATE', 'shape': (len(schema.state_names),)}
    return inputs, {ACTION: {'type': 'ACTION', 'shape': (len(schema.action_names),)}}


def local_weights(path):
    path = Path(path).expanduser()
    if path.is_dir():
        path /= 'model.safetensors'
    if not path.is_file() or path.suffix != '.safetensors':
        raise ValueError(f'Expected local safetensors weights: {path}')
    return path


def warmstart(model, path, *, replace_heads=(), rename=lambda name: name):
    """Load every shared tensor and explicitly initialize new embodiment heads."""
    path = local_weights(path)
    expected = model.state_dict()
    with safe_open(str(path), framework='pt') as source:
        tensors = {}
        for key in source.keys():
            name = rename(key)
            if name.startswith(replace_heads):
                continue
            if name in tensors or name not in expected or source.get_slice(key).get_shape() != list(expected[name].shape):
                raise ValueError(f'Incompatible pretrained tensor: {key}')
            tensors[name] = source.get_tensor(key)
        for alias, original in (source.metadata() or {}).items():
            name = rename(alias)
            if (not name.startswith(replace_heads) and name in expected
                    and name not in tensors and rename(original) in tensors):
                tensors[name] = tensors[rename(original)]
        missing = [name for name in expected if name not in tensors and not name.startswith(replace_heads)]
        if missing:
            raise ValueError(f'Pretrained checkpoint missing model tensors: {missing[:8]}')
        model.load_state_dict(tensors, strict=not replace_heads)


class ChunkAdapter(nn.Module):
    """Normalize for one model and return actions in the dataset's original units."""

    statistic_names = ('min', 'max')
    image_range = (0., 1.)

    def __init__(self, options, schema, statistics, *, normalization_units=None):
        super().__init__()
        self.options = deepcopy(options)
        self.schema, self.statistics = schema, statistics
        units_by_feature = normalization_units or {OBS_STATE: schema.state_units, ACTION: schema.action_units}
        for key, prefix in ((OBS_STATE, 'state'), (ACTION, 'action')):
            units = units_by_feature[key]
            a, b = (torch.as_tensor(statistics[key][name], dtype=torch.float32)
                    for name in self.statistic_names)
            if (any(value.shape != (len(units),) or not torch.isfinite(value).all()
                    for value in (a, b))):
                raise ValueError(f'Invalid {self.name} statistics for {key}')
            if self.statistic_names == ('min', 'max'):
                if (a > b).any():
                    raise ValueError(f'{self.name} minima exceed maxima for {key}')
                center, scale = (a + b) * .5, (b - a) * .5
            else:
                if (b < 0).any():
                    raise ValueError(f'{self.name} standard deviations must be nonnegative for {key}')
                center, scale = a, b
            if key == ACTION:
                ternary = torch.tensor([unit == 'ternary' for unit in units])
                center, scale = torch.where(ternary, 0., center), torch.where(ternary, 1., scale)
            self.register_buffer(prefix + '_center', center, persistent=False)
            self.register_buffer(prefix + '_scale', scale, persistent=False)

    @classmethod
    def statistics_spec(cls, model_config, schema):
        return StatisticsSpec({key: cls.statistic_names for key in (OBS_STATE, ACTION)})

    @staticmethod
    def validation_spec():
        return ValidationSpec('action_l1_normalized')

    def model_config(self):
        return deepcopy(self.options)

    def chunk_execution_spec(self):
        return ChunkExecutionSpec(self.n_action_steps, self.chunk_size)

    def live_batch(self, observation):
        return live_observation_batch(observation, self.schema)

    def _normalize(self, tensor, center, scale):
        return (tensor.to(center.device, dtype=torch.float32) - center) / torch.where(scale == 0, 1., scale)

    def _state_values(self, batch):
        return batch[OBS_STATE]

    def _action_values(self, batch):
        return batch[ACTION]

    def _action_padding(self, batch):
        return batch['action_is_pad'].to(self.state_center.device)

    def prepare(self, batch, *, training=False):
        tasks = batch.get('task')
        if not tasks or not all(isinstance(task, str) and task.strip() for task in tasks):
            raise ValueError(f'{self.name} requires one nonempty task instruction per observation')
        state = self._state_values(batch)
        result = {OBS_STATE: self._normalize(state, self.state_center, self.state_scale),
                  'task': list(tasks)}
        lo, hi = self.image_range
        for camera in self.schema.cameras:
            key = f'{OBS_IMAGES}.{camera}'
            image = batch[key]
            if image.dtype != torch.uint8:
                raise ValueError(f'{self.name} requires raw uint8 RGB for {key}')
            if not training and image.ndim == 5:
                image = batch['observation.current_images.' + camera]
            result[key] = image.to(self.state_center.device, dtype=torch.float32) * ((hi - lo) / 255.) + lo
            if training and key + '_is_pad' in batch:
                result[key + '_is_pad'] = batch[key + '_is_pad'].to(self.state_center.device)
        if training:
            result[ACTION] = self._normalize(self._action_values(batch), self.action_center, self.action_scale)
            result['action_is_pad'] = self._action_padding(batch)
        return result

    def compute_loss(self, batch):
        self.train()
        loss, metrics = self.policy(self.prepare(batch, training=True))
        return loss, {key: float(value) for key, value in metrics.items() if key != 'loss'}

    def _predict_normalized(self, batch):
        value = self.policy.predict_action_chunk(self.prepare(batch)).to(self.action_center.device).float()
        expected = (len(batch[OBS_STATE]), self.chunk_size, self.action_center.numel())
        if value.shape != expected or not torch.isfinite(value).all():
            raise ValueError(f'{self.name} predicted an invalid action chunk, expected {expected}')
        return value

    @torch.no_grad()
    def predict_chunk(self, batch):
        self.eval()
        return self._predict_normalized(batch) * self.action_scale + self.action_center

    @torch.no_grad()
    def validation_metrics(self, batch):
        self.eval()
        device = self.action_center.device
        with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
            torch.random.default_generator.manual_seed(0)
            if device.type == 'cuda':
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(0)
            prediction = self._predict_normalized(batch)
        target = self._normalize(self._action_values(batch), self.action_center, self.action_scale)
        mask = ~self._action_padding(batch)
        error = (prediction - target).abs()[mask]
        return {'action_l1_normalized': MetricValue(float(error.mean()), error.numel())}

    def optimizer_groups(self, *, learning_rate, backbone_learning_rate):
        return [{'params': [p for p in self.policy.parameters() if p.requires_grad], 'lr': learning_rate}]

    def reset(self):
        self.policy.reset()
