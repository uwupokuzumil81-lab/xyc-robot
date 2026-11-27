"""OpenWAM native video/action model on the XYC action contract."""

from pathlib import Path

import torch

from xyc.contracts import ACTION, OBS_STATE

from xyc.learning.data_spec import SampleSpec
from xyc.models.chunk_adapter import ChunkAdapter, local_weights, robot_features, warmstart
from .alpha80 import (
    ACTION_SLOTS, LIFT_HEIGHT_SLOT, POSITION_SLOTS, STATE_SLOTS, WIDTH, Alpha80Coordinates,
)
from .configuration_openwam import OpenWAMConfig, WAN_DEFAULTS


class OpenWAMAdapter(ChunkAdapter):
    name = 'openwam'

    @staticmethod
    def training_options(options, *, smoke=False, no_pretrained=False):
        if smoke:
            return {**options, 'smoke': True, 'pretrained': None, 'chunk_size': 4,
                    'n_action_steps': 2, 'video_stride': 1, 'num_steps': 2,
                    'canvas_size': (96, 64), 'gradient_checkpointing': False,
                    'wan': {**WAN_DEFAULTS, 'dim': 64, 'ffn_dim': 128, 'freq_dim': 32,
                            'text_dim': 32, 'num_heads': 2, 'num_layers': 1},
                    'action_hidden_dim': 64, 'action_ffn_dim': 128,
                    'vae': {'dim': 8, 'dec_dim': 8},
                    'text_encoder': {'vocab': 258, 'dim': 32, 'dim_attn': 32,
                                     'dim_ffn': 64, 'num_heads': 2, 'num_layers': 1}}
        if no_pretrained:
            raise ValueError('OpenWAM requires pretrained Wan video, VAE and text encoder weights')
        return options

    @staticmethod
    def sample_spec(model_config, schema):
        chunk = model_config.get('chunk_size', 32)
        stride = model_config.get('video_stride', 4)
        if type(chunk) is not int or type(stride) is not int or stride < 1 or chunk < 4 * stride or chunk % (4 * stride):
            raise ValueError('OpenWAM chunk size must be a positive multiple of 4 * video_stride')
        return SampleSpec(tuple(range(chunk)), image_offsets=tuple(range(0, chunk + 1, stride)), include_task=True)

    @classmethod
    def fit_statistics(cls, options, metadata, train_ids):
        spec = cls.statistics_spec(options, metadata.schema)
        if options.get('action_representation') != 'alpha80':
            return metadata.statistics(train_ids, spec)
        codec = Alpha80Coordinates(metadata.schema, metadata.assets)
        statistics = metadata.statistics(train_ids, spec, transform=lambda values: {
            OBS_STATE: codec.encode(values[OBS_STATE], state=True),
            ACTION: codec.encode(values[ACTION], state=False),
        })
        for key, slots, fitted in ((OBS_STATE, STATE_SLOTS, (*POSITION_SLOTS, LIFT_HEIGHT_SLOT)),
                                   (ACTION, ACTION_SLOTS, POSITION_SLOTS)):
            for slot in set(slots) - set(fitted):
                statistics[key]['min'][slot], statistics[key]['max'][slot] = -1., 1.
        statistics['alpha80_geometry'] = codec.geometry
        return statistics

    def __init__(self, model_config, schema, statistics, *, initialize_pretrained=True):
        alpha80 = model_config.get('action_representation') == 'alpha80'
        geometry = statistics.get('alpha80_geometry')
        if alpha80 and not geometry:
            raise ValueError('OpenWAM alpha80 requires calibrated TCP transforms fitted from the dataset')
        units = {key: ('native',) * WIDTH for key in (OBS_STATE, ACTION)} if alpha80 else None
        super().__init__(model_config, schema, statistics, normalization_units=units)
        self.codec = Alpha80Coordinates(schema, geometry, saved=geometry) if alpha80 else None
        options = dict(model_config)
        pretrained = options.pop('pretrained', None)
        inputs, outputs = robot_features(schema)
        if self.codec is not None:
            inputs[OBS_STATE]['shape'] = outputs[ACTION]['shape'] = (WIDTH,)
        if initialize_pretrained and not options.get('smoke'):
            if not pretrained:
                raise ValueError('Set OpenWAM model.pretrained to a local base safetensors file')
            pretrained = local_weights(pretrained)
        if not options.get('smoke'):
            assets = options.get('assets_path')
            if not assets or not Path(assets).expanduser().is_dir():
                raise ValueError('Set OpenWAM model.assets_path to the local Wan tokenizer directory')
            options['assets_path'] = str(Path(assets).expanduser())
        config = OpenWAMConfig(input_features=inputs, output_features=outputs, **options)
        from .modeling_openwam import OpenWAMPolicy
        self.policy = OpenWAMPolicy(config)
        self.chunk_size, self.n_action_steps = config.chunk_size, config.n_action_steps
        if initialize_pretrained and pretrained:
            heads = () if alpha80 else ('action_backbone.action_encoder.', 'action_backbone.action_decoder.',
                                        'proprio_encoder.')
            warmstart(self.policy.network, pretrained, rename=lambda key: key.removeprefix('network.'),
                      replace_heads=heads)

    def _state_values(self, batch):
        state = batch[OBS_STATE]
        return torch.from_numpy(self.codec.encode(state.detach().cpu().numpy(), state=True)) if self.codec else state

    def _action_values(self, batch):
        action = batch[ACTION]
        return torch.from_numpy(self.codec.encode(action.detach().cpu().numpy(), state=False)) if self.codec else action

    def _action_padding(self, batch):
        pad = super()._action_padding(batch)
        if self.codec is None:
            return pad
        native_pad = torch.ones((*pad.shape, WIDTH), device=pad.device, dtype=torch.bool)
        native_pad[..., list(ACTION_SLOTS)] = pad.unsqueeze(-1)
        return native_pad

    def _normalize(self, tensor, center, scale):
        normalized = super()._normalize(tensor, center, scale)
        return torch.where(scale == 0, 0., normalized).clamp(-1., 1.) if self.codec else normalized

    @torch.no_grad()
    def predict_chunk(self, batch):
        native = super().predict_chunk(batch)
        if self.codec is None:
            return native
        converted = self.codec.decode(native.cpu().numpy(), batch[OBS_STATE].detach().cpu().numpy())
        return torch.from_numpy(converted).to(native.device)
