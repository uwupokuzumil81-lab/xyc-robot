"""Device selection, FSDP2 collectives, and portable training state."""

import os

import torch
import torch.distributed as dist


class TrainingParallel:
    def __init__(self, config):
        self.sharded = config.strategy == 'fsdp2'
        self.world_size = int(os.environ.get('WORLD_SIZE', '1'))
        self.rank = int(os.environ.get('RANK', '0'))
        self.device = torch.device(config.device)
        self.precision = config.precision
        if self.sharded:
            if self.world_size < 2 or self.device.type != 'cuda' or 'LOCAL_RANK' not in os.environ:
                raise ValueError('FSDP2 requires CUDA and torchrun with at least two processes')
            self.device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
        elif self.world_size != 1:
            raise ValueError('Select strategy fsdp2 when launching multiple training processes')
        self.aliases = set()

    @property
    def primary(self):
        return self.rank == 0

    def __enter__(self):
        if self.device.type == 'cuda':
            if not torch.cuda.is_available():
                raise ValueError('CUDA is unavailable in this Python environment')
            torch.cuda.set_device(self.device.index if self.device.index is not None else 0)
        if self.precision == 'bfloat16' and (
            self.device.type != 'cuda' or not torch.cuda.is_bf16_supported()
        ):
            raise ValueError('bfloat16 requires a CUDA GPU supporting BF16')
        if self.sharded:
            dist.init_process_group(backend='nccl', device_id=self.device)
        return self

    def __exit__(self, *_):
        if self.sharded:
            dist.destroy_process_group()

    def prepare(self, adapter):
        if not self.sharded:
            return adapter.to(self.device)
        try:
            from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard, register_fsdp_forward_method
        except ImportError as exc:
            raise ValueError('This Python environment does not provide the public PyTorch FSDP2 API') from exc

        seen = set()
        for name, parameter in adapter.state_dict(keep_vars=True).items():
            if id(parameter) in seen:
                self.aliases.add(name)
            seen.add(id(parameter))
        policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16 if self.precision == 'bfloat16' else None,
            reduce_dtype=torch.float32, cast_forward_inputs=False,
        )

        def shard(module):
            return fully_shard(module, mp_policy=policy, reshard_after_forward=True)

        if hasattr(adapter, 'shard_submodules'):
            adapter.shard_submodules(shard)
        shard(adapter)
        register_fsdp_forward_method(adapter, 'compute_loss')
        register_fsdp_forward_method(adapter, 'validation_metrics')
        return adapter

    def sum(self, values):
        if not self.sharded:
            return values
        tensor = torch.tensor(values, dtype=torch.float64, device=self.device)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return tensor.tolist()

    def gather_rng(self, state):
        if not self.sharded:
            return state
        states = [None] * self.world_size if self.primary else None
        dist.gather_object(state, states, dst=0)
        return states

    def checkpoint_state(self, adapter, optimizer):
        if not self.sharded:
            return None, optimizer.state_dict()
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict

        weights, state = get_state_dict(
            adapter, optimizer, options=StateDictOptions(full_state_dict=True, cpu_offload=True),
        )
        if self.primary:
            # AdamW creates moments lazily. An unused parameter has an empty state.
            for group in state['param_groups']:
                for name in group['params']:
                    state['state'].setdefault(name, {})
        return {name: value for name, value in weights.items() if name not in self.aliases}, state

    def restore_optimizer(self, adapter, optimizer, state):
        if self.sharded:
            from torch.distributed.checkpoint.state_dict import StateDictOptions, set_optimizer_state_dict

            set_optimizer_state_dict(adapter, optimizer, state,
                                     options=StateDictOptions(full_state_dict=True, cpu_offload=True))
            return
        optimizer.load_state_dict(state)
        for entry in optimizer.state.values():
            for key, value in entry.items():
                if torch.is_tensor(value) and key != 'step':
                    entry[key] = value.to(self.device)
