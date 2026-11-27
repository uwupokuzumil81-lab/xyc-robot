"""FastWAM future-video supervision and action-only prediction."""

import re
from pathlib import Path

from xyc.learning.data_spec import SampleSpec
from xyc.models.chunk_adapter import ChunkAdapter, local_weights, robot_features, warmstart
from .configuration_fastwam import (
    FastWAMConfig, default_action_dit_config, default_video_dit_config,
)


class FastWAMAdapter(ChunkAdapter):
    name = 'fastwam'

    @staticmethod
    def training_options(options, *, smoke=False, no_pretrained=False):
        if smoke:
            return {**options, 'smoke': True, 'pretrained': None, 'action_horizon': 4,
                    'n_action_steps': 2, 'num_video_frames': 5, 'action_video_freq_ratio': 1,
                    'image_size': (32, 128), 'num_inference_steps': 2, 'context_len': 16,
                    'tokenizer_max_len': 16, 'torch_dtype': 'float32', 'freeze_video_expert': False}
        if no_pretrained:
            raise ValueError('FastWAM uses pretrained Wan video, action, VAE and text encoder weights')
        return options

    @staticmethod
    def sample_spec(model_config, schema):
        chunk = model_config.get('action_horizon', 32)
        stride = model_config.get('action_video_freq_ratio', 4)
        frames = model_config.get('num_video_frames', 33)
        if type(chunk) is not int or type(stride) is not int or stride < 1 or frames != chunk + 1 or chunk < 4 * stride or chunk % (4 * stride):
            raise ValueError('FastWAM requires a video window spanning an action horizon divisible by 4 * stride')
        return SampleSpec(tuple(range(chunk)), image_offsets=tuple(range(0, frames, stride)), include_task=True)

    def __init__(self, model_config, schema, statistics, *, initialize_pretrained=True):
        super().__init__(model_config, schema, statistics)
        options = dict(model_config)
        pretrained = options.pop('pretrained', None)
        if initialize_pretrained and not options.get('smoke'):
            if not pretrained:
                raise ValueError('Set FastWAM model.pretrained to a local base safetensors file')
            pretrained = local_weights(pretrained)
        if not options.get('smoke'):
            for name in ('vae_model_id', 'text_encoder_model_id', 'tokenizer_model_id'):
                asset = options.get(name)
                if not asset or not Path(asset).expanduser().is_dir():
                    raise ValueError(f'Set FastWAM model.{name} to its local asset directory')
                options[name] = str(Path(asset).expanduser())
        inputs, outputs = robot_features(schema)
        if options.get('smoke'):
            dim = len(schema.action_names)
            small = dict(hidden_dim=64, ffn_dim=128, freq_dim=32, text_dim=32,
                         num_heads=2, attn_head_dim=32, num_layers=1)
            options.update(video_dit_config={**default_video_dit_config(dim), **small},
                           action_dit_config={**default_action_dit_config(dim), **small},
                           image_size=(32, 32 * len(schema.cameras)))
        config = FastWAMConfig(input_features=inputs, output_features=outputs, **options)
        from .modeling_fastwam import FastWAMPolicy
        self.policy = FastWAMPolicy(config)
        self.chunk_size, self.n_action_steps = config.action_horizon, config.n_action_steps
        if initialize_pretrained and pretrained:
            warmstart(self.policy, pretrained, rename=_layer_name,
                      replace_heads=('model.proprio_encoder.',
                                     'model.mot.mixtures.action.action_encoder.',
                                     'model.mot.mixtures.action.head.'))


def _layer_name(name):
    return re.sub(r'^model\.mot\.mixtures\.([^.]+)\.blocks\.(\d+)\.',
                  r'model.mot.layers.\2.blocks.\1.', name)
