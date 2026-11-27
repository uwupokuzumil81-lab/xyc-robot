"""Select a world and apply scene-specific changes to its default layout."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from random import Random
from xml.etree import ElementTree as ET

import yaml


DEFAULT_SCENE = 'blue_block_brown_bowl'
SIM_ASSETS = Path(__file__).resolve().with_name('assets')


@dataclass(frozen=True)
class ObjectPositions:
    stamp_ns: int
    positions: dict[str, tuple[float, float, float]]


@dataclass(frozen=True)
class Scene:
    source: Path
    world_name: str
    randomize: dict

    def world(self, seed):
        tree = ET.parse(self.source)
        world = tree.find('world')
        poses = {model.get('name'): model.find('pose') for model in world.findall('model')}
        for model in world.findall('include'):
            name = model.findtext('name') or Path(model.findtext('uri', '')).name
            poses[name] = model.find('pose')

        rng = Random(seed)
        for name, variation in self.randomize.items():
            pose = poses.get(name)
            if pose is None or not pose.text:
                raise ValueError(f'{self.source.name}: randomized model {name!r} needs a default pose')
            coordinates = pose.text.split()
            if len(coordinates) < 2:
                raise ValueError(f'{self.source.name}: invalid pose for model {name!r}')
            x, y = map(float, coordinates[:2])
            dx, dy = variation.get('xy_jitter_m', (0., 0.))
            if not all(isinstance(amount, (int, float)) and isfinite(amount) and amount >= 0
                       for amount in (dx, dy)):
                raise ValueError(f'{name}: xy_jitter_m needs two non-negative distances')
            side = 1
            if variation.get('mirror_y', False):
                y = abs(y)
                side = rng.choice((-1, 1))
            coordinates[0] = f'{rng.uniform(x - dx, x + dx):.4f}'
            coordinates[1] = f'{side * rng.uniform(y - dy, y + dy):.4f}'
            pose.text = ' '.join(coordinates)

        return tree


def load_scene(name, *, assets=SIM_ASSETS):
    if not name or Path(name).name != name or name in ('.', '..'):
        raise ValueError(f'Invalid scene name: {name!r}')
    config_path = assets / 'scenes' / f'{name}.yaml'
    if not config_path.is_file():
        raise ValueError(f'Unknown simulation scene {name!r}: {config_path}')
    try:
        config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
        world_file = config.get('world') if isinstance(config, dict) else None
        if (not isinstance(world_file, str) or Path(world_file).name != world_file
                or Path(world_file).suffix != '.sdf'):
            raise ValueError(f'{config_path.name}: world must be an SDF filename')
        randomize = config.get('randomize', {})
        if not isinstance(randomize, dict) or any(not isinstance(value, dict)
                                                   for value in randomize.values()):
            raise ValueError(f'{config_path.name}: randomize must map model names to settings')
        source = assets / 'worlds' / world_file
        world = ET.parse(source).find('world')
    except (yaml.YAMLError, ET.ParseError) as exc:
        raise ValueError(f'Invalid simulation scene {name!r}: {exc}') from exc
    if world is None or not world.get('name'):
        raise ValueError(f'{source.name}: expected a named SDF world')
    return Scene(source, world.get('name'), randomize)
