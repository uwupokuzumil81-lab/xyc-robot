"""Common optimizer, validation, checkpoint and resume loop for policy adapters."""

from contextlib import nullcontext
from dataclasses import replace
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from .checkpoint import load_checkpoint, refresh_checkpoint_indexes, save_checkpoint
from xyc.io import write_json
from .dataset import EpisodeDataset
from .dataset_metadata import DatasetMetadata
from .parallel import TrainingParallel
from .registry import make_policy, policy_adapter
from xyc.contracts import OBS_STATE
from xyc.locking import acquire_file_lock


class StepBatches(Sampler):
    """Yield deterministic per-rank microbatches from an optimizer-step cursor."""
    def __init__(self, length, batch_size, start, end, seed, *, rank=0, world_size=1,
                 accumulation=1, epoch_sampling=False):
        self.length, self.batch_size = length, batch_size
        self.start, self.end, self.seed = start, end, seed
        self.rank, self.world_size = rank, world_size
        self.microbatch = batch_size * world_size
        self.global_batch = self.microbatch * accumulation
        self.steps_per_epoch = math.ceil(length / self.global_batch)
        self.epoch_sampling = epoch_sampling

    def microbatch_sizes(self, step):
        remaining = self.global_batch
        if self.epoch_sampling:
            remaining = min(remaining, self.length - step % self.steps_per_epoch * self.global_batch)
        return [min(self.microbatch, remaining - offset) for offset in range(0, remaining, self.microbatch)]

    def local_size(self, size):
        return (size + self.world_size - self.rank - 1) // self.world_size

    def local_indices(self, block):
        local = block[self.rank::self.world_size]
        # Empty tail ranks must still take part in the model's collectives.
        return (local if len(local) else block[:1]).tolist()

    def __iter__(self):
        epoch = -1
        for step in range(self.start, self.end):
            if self.epoch_sampling:
                current, offset = divmod(step, self.steps_per_epoch)
                if current != epoch:
                    indices = torch.randperm(self.length, generator=torch.Generator().manual_seed(self.seed + current))
                    epoch = current
                start = offset * self.global_batch
                batch = indices[start:start + self.global_batch]
            else:
                generator = torch.Generator().manual_seed(self.seed + step)
                batch = torch.randint(self.length, (self.global_batch,), generator=generator)
            for block in batch.split(self.microbatch):
                yield self.local_indices(block)

    def __len__(self):
        return sum(len(self.microbatch_sizes(step)) for step in range(self.start, self.end))


def worker_init(_):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def rng_state(device):
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None}


def restore_rng(value, device):
    random.setstate(value['python'])
    np.random.set_state(value['numpy'])
    torch.set_rng_state(value['torch'].cpu())
    if value['cuda'] is not None and device.type == 'cuda':
        state = value['cuda']
        if isinstance(state, list):
            state = state[device.index or 0]
        torch.cuda.set_rng_state(state.cpu(), device)


def seed_training(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def validate_resume(config, previous):
    # Paths may change when moving a run to a cloud machine; content is checked separately.
    allowed = {'dataset', 'output_dir', 'steps', 'save_every', 'eval_every', 'eval_batches',
               'log_every', 'num_workers', 'device', 'cpu_threads'}
    previous = {'epochs': None, 'epoch_sampling': False, 'gradient_accumulation_steps': 1,
                'strategy': 'single', **previous}
    current = config.to_dict()
    for key in set(previous) | set(current):
        if key not in allowed and current.get(key) != previous.get(key):
            raise ValueError('Resume cannot change training setting: ' + key)
    if config.scheduler == 'cosine' and config.steps != previous['steps']:
        raise ValueError('Cosine resume must retain the original total step count')


def train(config, *, resume=None, progress=print):
    config.validate()
    with TrainingParallel(config) as parallel:
        return _train(config, parallel, resume=resume, progress=progress)


def _train(config, parallel, *, resume, progress):
    device = parallel.device
    torch.set_num_threads(config.cpu_threads)
    cv2.setNumThreads(1)
    seed_training(config.seed)
    metadata = DatasetMetadata(config.dataset, config.cameras)
    train_ids, val_ids = metadata.split(validation_fraction=config.validation_fraction, seed=config.seed,
                                       train_episodes=config.train_episodes,
                                       validation_episodes=config.validation_episodes)
    fingerprint = metadata.fingerprint(train_ids + val_ids)
    length = sum(metadata.episodes[i].length for i in train_ids)
    global_batch = config.batch_size * config.gradient_accumulation_steps * parallel.world_size
    if config.epochs is not None:
        config = replace(config, steps=math.ceil(length / global_batch) * config.epochs)
        if config.warmup_steps > config.steps:
            raise ValueError('warmup_steps exceeds the optimizer updates in this epoch schedule')
    root = Path(config.output_dir).resolve()
    descriptor = None
    if parallel.primary:
        root.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = acquire_file_lock(root / '.training.lock')
        except OSError as exc:
            raise FileExistsError('Another trainer owns this run: ' + str(root)) from exc
    dataset = validation = None
    try:
        if parallel.primary and not resume and ((root / 'run.json').exists() or list(root.glob('checkpoint-*'))):
            raise FileExistsError('Run already exists: choose a new output_dir or explicitly resume it')
        factory = policy_adapter(config.policy)
        validation_spec = factory.validation_spec()
        start, best_metric, saved_state = 0, validation_spec.initial_best(), None
        if resume:
            adapter, manifest, saved_path = load_checkpoint(resume, device='cpu')
            validate_resume(config, manifest['train_config'])
            if manifest.get('world_size', 1) != parallel.world_size:
                raise ValueError('Resume requires the original world size')
            if (manifest['dataset_fingerprint'] != fingerprint
                    or json.dumps(manifest['schema'], sort_keys=True) != json.dumps(metadata.schema.to_dict(), sort_keys=True)
                    or manifest['train_episodes'] != train_ids or manifest['validation_episodes'] != val_ids):
                raise ValueError('Resume dataset, schema or episode split differs from the checkpoint')
            if (manifest.get('validation_spec') is not None
                    and manifest['validation_spec'] != validation_spec.to_dict()):
                raise ValueError('Resume cannot change the validation definition')
            if parallel.primary:
                refresh_checkpoint_indexes(root, validation_spec)
            # Only load optimizer/RNG pickle from this project's trusted training runs.
            saved_state = torch.load(saved_path / 'training.pt', map_location='cpu', weights_only=False,
                                     mmap=parallel.sharded)
            start, best_metric = manifest['step'], saved_state['best_metric']
        else:
            options = config.model
            fit_statistics = getattr(factory, 'fit_statistics', None)
            statistics = (fit_statistics(options, metadata, train_ids) if fit_statistics is not None
                          else metadata.statistics(train_ids, factory.statistics_spec(options, metadata.schema)))
            if parallel.sharded and hasattr(factory, 'fsdp2_options'):
                options = factory.fsdp2_options(options)
            adapter = make_policy(config.policy, model_config=options, schema=metadata.schema,
                                  statistics=statistics)
        if config.steps <= start:
            raise ValueError('Total steps must be greater than the checkpoint step')
        model_options = adapter.model_config()
        parameters = sum(p.numel() for p in adapter.parameters())
        adapter = parallel.prepare(adapter)
        optimizer = torch.optim.AdamW(adapter.optimizer_groups(learning_rate=config.learning_rate,
                                     backbone_learning_rate=config.backbone_learning_rate),
                                     weight_decay=config.weight_decay,
                                     foreach=False if parallel.sharded else None)

        def lr_scale(step):
            if step < config.warmup_steps:
                return (step + 1) / config.warmup_steps
            if config.scheduler == 'constant':
                return 1.
            fraction = (step - config.warmup_steps) / max(1, config.steps - config.warmup_steps)
            return .5 * (1 + math.cos(math.pi * min(1., fraction)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
        if saved_state:
            parallel.restore_optimizer(adapter, optimizer, saved_state['optimizer'])
            scheduler.load_state_dict(saved_state['scheduler'])
            rng = saved_state['rng']
            restore_rng(rng[parallel.rank] if parallel.sharded else rng, device)
            del saved_state
        elif parallel.sharded:
            seed_training(config.seed + parallel.rank)
        sample_spec = adapter.sample_spec(config.model, metadata.schema)
        dataset = EpisodeDataset(metadata, train_ids, spec=sample_spec)
        validation = EpisodeDataset(metadata, val_ids, spec=sample_spec)
        sampler = StepBatches(len(dataset), config.batch_size, start, config.steps, config.seed,
                              rank=parallel.rank, world_size=parallel.world_size,
                              accumulation=config.gradient_accumulation_steps,
                              epoch_sampling=config.epochs is not None or config.epoch_sampling)
        loader = DataLoader(dataset, batch_sampler=sampler,
                            num_workers=config.num_workers, worker_init_fn=worker_init,
                            generator=torch.Generator().manual_seed(config.seed),
                            multiprocessing_context='spawn' if parallel.sharded and config.num_workers else None,
                            pin_memory=device.type == 'cuda')
        # Spread a bounded validation budget across entire episodes, not only their opening frames.
        validation_indices = np.linspace(0, max(0, len(validation) - 1),
                                         min(len(validation), config.eval_batches * sampler.microbatch), dtype=int)
        val_batches = [validation_indices[i:i + sampler.microbatch]
                       for i in range(0, len(validation_indices), sampler.microbatch)]
        val_loader = DataLoader(validation, num_workers=0,
                                batch_sampler=[sampler.local_indices(block) for block in val_batches],
                                generator=torch.Generator().manual_seed(config.seed + 1)) if val_ids else None
        base_manifest = {'policy': config.policy, 'model_config': model_options,
                         'sample_spec': sample_spec.to_dict(), 'validation_spec': validation_spec.to_dict(),
                         'statistics_spec': adapter.statistics_spec(config.model, metadata.schema).to_dict(),
                         'schema': metadata.schema.to_dict(), 'statistics': adapter.statistics,
                         'robot_assets': metadata.assets, 'dataset_fingerprint': fingerprint,
                         'train_episodes': train_ids, 'validation_episodes': val_ids,
                         'world_size': parallel.world_size, 'global_batch_size': global_batch,
                         'train_config': config.to_dict()}
        if parallel.primary:
            write_json(root / 'run.json', base_manifest)
            progress(f'Train {train_ids}, validation {val_ids}; {len(dataset)} frames; '
                     f'{parameters:,} parameters on {config.strategy}; {parallel.world_size} device(s); '
                     f'global batch {global_batch}; steps {start}->{config.steps}')
        started, last_time = time.perf_counter(), time.perf_counter()
        last_validation, checkpoint_path, validation_values = None, None, {}
        log_file = (root / 'metrics.jsonl').open('a', encoding='utf-8') if parallel.primary else nullcontext()
        with log_file as log:
            batches = iter(loader)
            for step in range(start + 1, config.steps + 1):
                sizes = sampler.microbatch_sizes(step - 1)
                microbatches = list(islice(batches, len(sizes)))
                weights = [
                    (adapter.loss_weight(batch) if hasattr(adapter, 'loss_weight') else len(batch[OBS_STATE]))
                    if sampler.local_size(size) else 0
                    for size, batch in zip(sizes, microbatches, strict=True)
                ]
                total_weight, = parallel.sum([sum(weights)])
                fetched = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                losses = {}
                for batch, weight in zip(microbatches, weights, strict=True):
                    with precision_context(config):
                        loss, terms = adapter.compute_loss(batch)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'Non-finite loss at step {step}')
                    (loss * (weight * parallel.world_size / total_weight)).backward()
                    for key, value in {**terms, 'loss': float(loss.detach())}.items():
                        losses[key] = losses.get(key, 0.) + float(value) * weight / total_weight
                norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), config.grad_clip_norm,
                                                      error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                computed = time.perf_counter()
                keys = sorted(losses)
                terms = dict(zip(keys, parallel.sum([losses[key] for key in keys]), strict=True))
                record = {'step': step, **terms, 'grad_norm': float(norm),
                          'learning_rate': optimizer.param_groups[0]['lr'],
                          'data_seconds': fetched - last_time, 'compute_seconds': computed - fetched}
                if sampler.epoch_sampling:
                    record['epoch'] = (step - 1) // sampler.steps_per_epoch + 1
                improved = False
                step_validation = {}
                if val_loader and (step % config.eval_every == 0 or step == config.steps):
                    totals, weights = {}, {}
                    for indices, val_batch in zip(val_batches, val_loader, strict=True):
                        with precision_context(config):
                            metrics = adapter.validation_metrics(val_batch)
                        if validation_spec.primary not in metrics:
                            raise ValueError('Adapter omitted its declared primary validation metric')
                        for name, metric in metrics.items():
                            weight = metric.weight if sampler.local_size(len(indices)) else 0.
                            totals[name] = totals.get(name, 0.) + metric.value * weight
                            weights[name] = weights.get(name, 0.) + weight
                    validation_values = {}
                    for name in sorted(totals):
                        total, weight = parallel.sum([totals[name], weights[name]])
                        validation_values[name] = total / weight
                    last_validation = validation_values[validation_spec.primary]
                    step_validation = {'validation_' + name: value for name, value in validation_values.items()}
                    record.update(step_validation)
                    improved = validation_spec.improved(last_validation, best_metric)
                    if improved:
                        best_metric = last_validation
                if parallel.primary and (step % config.log_every == 0 or step == start + 1 or step == config.steps):
                    log.write(json.dumps(record, allow_nan=False) + '\n')
                    log.flush()
                    progress(f"step {step}/{config.steps} loss={record['loss']:.5f} "
                             f"data={record['data_seconds']:.3f}s compute={record['compute_seconds']:.3f}s")
                if step % config.save_every == 0 or step == config.steps or improved:
                    weights, optimizer_state = parallel.checkpoint_state(adapter, optimizer)
                    rng = parallel.gather_rng(rng_state(device))
                    if parallel.primary:
                        state = {'step': step, 'optimizer': optimizer_state, 'scheduler': scheduler.state_dict(),
                                 'rng': rng, 'best_metric': best_metric}
                        checkpoint_path = save_checkpoint(
                            root, adapter, {**base_manifest, 'step': step, **step_validation}, state,
                            model_state=weights,
                        )
                        del state
                    del weights, optimizer_state
                last_time = time.perf_counter()
        if not parallel.primary:
            return None
        result = {'step': config.steps, 'checkpoint': str(checkpoint_path),
                  'elapsed_seconds': time.perf_counter() - started, 'last_loss': record['loss'],
                  **{'validation_' + name: value for name, value in validation_values.items()}}
        write_json(root / 'result.json', result)
        return result
    finally:
        if dataset is not None:
            dataset.close()
        if validation is not None:
            validation.close()
        if descriptor is not None:
            os.close(descriptor)


def precision_context(config):
    return (torch.autocast(device_type='cuda', dtype=torch.bfloat16)
            if config.precision == 'bfloat16' else nullcontext())
