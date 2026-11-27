"""Strict, model-independent training settings and project-relative paths."""

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
import yaml


@dataclass
class TrainConfig:
    dataset: str
    output_dir: str
    policy: str = 'act'
    model: dict = field(default_factory=dict)
    cameras: list[str] | None = None
    steps: int = 10000
    epochs: int | None = None
    epoch_sampling: bool = False
    batch_size: int = 8
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-5
    backbone_learning_rate: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip_norm: float = 10.
    scheduler: str = 'constant'
    warmup_steps: int = 0
    save_every: int = 1000
    eval_every: int = 1000
    eval_batches: int = 4
    log_every: int = 10
    num_workers: int = 0
    seed: int = 42
    validation_fraction: float = .2
    train_episodes: list[int] | None = None
    validation_episodes: list[int] | None = None
    device: str = 'cuda'
    precision: str = 'float32'
    strategy: str = 'single'
    cpu_threads: int = 4

    def validate(self):
        for name in ('steps', 'batch_size', 'gradient_accumulation_steps', 'save_every', 'eval_every',
                     'eval_batches', 'log_every', 'cpu_threads'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.epochs is not None and (type(self.epochs) is not int or self.epochs < 1):
            raise ValueError('epochs must be a positive integer')
        if type(self.epoch_sampling) is not bool:
            raise ValueError('epoch_sampling must be a boolean')
        if (self.num_workers < 0 or self.warmup_steps < 0 or self.epochs is None and self.warmup_steps > self.steps
                or self.learning_rate <= 0 or self.backbone_learning_rate <= 0
                or self.weight_decay < 0 or self.grad_clip_norm <= 0
                or self.scheduler not in ('constant', 'cosine') or self.precision not in ('float32', 'bfloat16')
                or self.strategy not in ('single', 'fsdp2')
                or not 0 <= self.validation_fraction < 1):
            raise ValueError('Invalid training, optimizer or precision setting')
        return self

    def to_dict(self):
        return asdict(self)




def load_config(path):
    path = Path(path).expanduser().resolve()
    value = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict) or set(value) - {f.name for f in fields(TrainConfig)}:
        raise ValueError('Unknown or malformed training settings')
    base = next((p for p in path.parents if (p / 'pyproject.toml').is_file()), path.parent)
    for key in ('dataset', 'output_dir'):
        target = Path(value[key]).expanduser()
        value[key] = str((base / target).resolve()) if not target.is_absolute() else str(target.resolve())
    return TrainConfig(**value).validate()
