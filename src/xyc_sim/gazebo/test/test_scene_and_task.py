from random import Random
from xml.etree import ElementTree as ET

from xyc_sim.common.scene import DEFAULT_SCENE, load_scene
from xyc_sim.common.tasks.pick_place import PickPlace, StablePlacement


def test_existing_scene_keeps_seeded_placement():
    scene = load_scene(DEFAULT_SCENE)
    source = ET.parse(scene.source)
    block = source.find('./world/include[uri="model://blue_block"]/pose')
    bowl = source.find('./world/include[uri="model://brown_bowl"]/pose')
    x, y, *rest = block.text.split()

    for seed in (0, 1):
        rng = Random(seed)
        side = rng.choice((-1, 1))
        expected_x = f'{rng.uniform(float(x) - .015, float(x) + .015):.4f}'
        expected_y = f'{side * rng.uniform(abs(float(y)) - .015, abs(float(y)) + .015):.4f}'
        generated = scene.world(seed)
        actual = generated.find('./world/include[uri="model://blue_block"]/pose')
        assert actual.text.split() == [expected_x, expected_y, *rest]
        assert actual.attrib == block.attrib
        assert generated.find('./world/include[uri="model://brown_bowl"]/pose').text == bowl.text


def test_fixed_scene_uses_sdf_world_name_and_default_pose(tmp_path):
    configs = tmp_path / 'scenes'
    worlds = tmp_path / 'worlds'
    configs.mkdir(parents=True)
    worlds.mkdir()
    (configs / 'fixed.yaml').write_text('world: test.sdf\n')
    (worlds / 'test.sdf').write_text(
        '<sdf><world name="tabletop"><include><uri>model://cup</uri>'
        '<pose>1 2 3 0 0 0</pose></include></world></sdf>')
    scene = load_scene('fixed', assets=tmp_path)
    assert scene.world_name == 'tabletop'
    generated = scene.world(17)
    assert generated.findtext('./world/include/pose') == '1 2 3 0 0 0'
    assert generated.find('./world/plugin') is None


def test_bowl_success_requires_staying_inside_and_still():
    target = (0., 0., 0.)
    inside = (0., 0., .025)
    moved = (.004, 0., .025)
    outside = (.055, 0., .025)
    placement = StablePlacement(PickPlace.placement_radius, PickPlace.placement_height)
    assert not placement.update(inside, target, 100_000_000)
    assert not placement.update(moved, target, 500_000_000)
    assert not placement.update(moved, target, 899_000_000)
    assert placement.update(moved, target, 900_000_000)
    assert not placement.update(outside, target, 1_000_000_000)
    assert not placement.update(inside, target, 1_400_000_000)
