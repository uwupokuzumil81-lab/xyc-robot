"""SmolVLA language and image preprocessing on the common XYC batches."""

from pathlib import Path

import torch

from xyc.contracts import OBS_STATE
from xyc.learning.data_spec import SampleSpec
from xyc.models.chunk_adapter import ChunkAdapter, robot_features, warmstart
from .configuration_smolvla import SmolVLAConfig, read_base_config


class SmolVLAAdapter(ChunkAdapter):
    name = 'smolvla'
    statistic_names = ('mean', 'std')

    @staticmethod
    def training_options(options, *, smoke=False, no_pretrained=False):
        if smoke:
            return {**options, 'smoke': True, 'pretrained': None, 'chunk_size': 4,
                    'n_action_steps': 2, 'num_steps': 2, 'resize_imgs_with_padding': (32, 32),
                    'num_expert_layers': 2, 'num_vlm_layers': 2, 'expert_width_multiplier': 1.0,
                    'tokenizer_max_length': 16, 'freeze_vision_encoder': False,
                    'train_expert_only': False}
        if no_pretrained:
            raise ValueError('SmolVLA uses the local full base checkpoint, including its vision backbone')
        return options

    @staticmethod
    def sample_spec(model_config, schema):
        return SampleSpec(tuple(range(model_config.get('chunk_size', 50))), include_task=True)

    def __init__(self, model_config, schema, statistics, *, initialize_pretrained=True):
        super().__init__(model_config, schema, statistics)
        options = dict(model_config)
        pretrained = options.pop('pretrained', None)
        if options.get('load_vlm_weights'):
            raise ValueError('Use the full SmolVLA model checkpoint for pretrained weights')
        if initialize_pretrained and not options.get('smoke'):
            if not pretrained or not (Path(pretrained).expanduser() / 'model.safetensors').is_file():
                raise ValueError('Set SmolVLA model.pretrained to the local full base checkpoint directory')
        inputs, outputs = robot_features(schema)
        config = SmolVLAConfig(input_features=inputs, output_features=outputs, **options)
        from .modeling_smolvla import SmolVLAPolicy
        self.policy = SmolVLAPolicy(config)
        self.chunk_size, self.n_action_steps = config.chunk_size, config.n_action_steps
        if initialize_pretrained and pretrained:
            saved = read_base_config(pretrained)
            for name in ('max_state_dim', 'max_action_dim', 'num_vlm_layers', 'num_expert_layers',
                         'self_attn_every_n_layers', 'expert_width_multiplier', 'attention_mode',
                         'add_image_special_tokens', 'adapt_to_pi_aloha', 'use_delta_joint_actions_aloha'):
                original, selected = saved.get(name, getattr(SmolVLAConfig(), name)), getattr(config, name)
                if name == 'num_expert_layers':
                    original, selected = max(original, 0), max(selected, 0)
                if original != selected:
                    raise ValueError(f'SmolVLA base architecture/coordinates differ: {name}')
            warmstart(self.policy, pretrained, replace_heads=(
                'model.state_proj.', 'model.action_in_proj.', 'model.action_out_proj.'))

    def prepare(self, batch, *, training=False):
        result = super().prepare(batch, training=training)
        config = self.policy.config
        tokenizer = self.policy.model.vlm_with_expert.tokenizer
        tokens = tokenizer([task.rstrip() + '\n' for task in result.pop('task')],
                           max_length=config.tokenizer_max_length, padding=config.pad_language_to,
                           truncation=True, return_tensors='pt')
        device = result[OBS_STATE].device
        result['observation.language.tokens'] = tokens.input_ids.to(device)
        result['observation.language.attention_mask'] = tokens.attention_mask.to(device=device, dtype=torch.bool)
        return result

    @staticmethod
    def loss_weight(batch):
        return (~batch['action_is_pad']).sum().item()
