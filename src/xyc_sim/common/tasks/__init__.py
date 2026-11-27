"""Scripted task definitions shared by the simulation backends."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

from .pick_place import INSTRUCTION, PickPlace
from .stack import STACK_ORDER, StackBlocks, stack_instruction


@dataclass(frozen=True)
class Task:
    instruction: str
    create_expert: Callable
    episode_frames: int
    objects: tuple[str, ...]


DEFAULT_EXPERT = 'pick_place'
TASKS = {
    DEFAULT_EXPERT: Task(INSTRUCTION, PickPlace, 600, ('base_link', PickPlace.block_name, PickPlace.target_name)),
    'stack': Task(stack_instruction(STACK_ORDER), StackBlocks, 900, ('base_link', *STACK_ORDER)),
}


def scripted_task(expert, stack_order=None):
    if expert is not None and expert not in TASKS:
        raise ValueError(f'Unknown scripted task {expert!r}. Available: {", ".join(TASKS)}')
    task = TASKS.get(expert)
    if stack_order is None:
        return task
    if expert != 'stack':
        raise ValueError('--stack-order requires --expert stack')
    order = tuple(f'{color.strip().lower()}_block' for color in stack_order.split(','))
    if sorted(order) != sorted(STACK_ORDER):
        raise ValueError('--stack-order needs green, blue and orange once each, from bottom to top')
    return replace(task, instruction=stack_instruction(order), create_expert=partial(StackBlocks, order=order))
