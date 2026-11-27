"""Build MuJoCo tabletop bodies from the XYC scene assets used by Gazebo."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np


def _numbers(text):
    return [float(value) for value in text.split()]


def _transform(element, frames):
    pose = element.find('pose')
    if pose is None:
        return np.zeros(3), np.array([1., 0., 0., 0.])
    x, y, z, roll, pitch, yaw = _numbers(pose.text)
    rotation = np.empty(4)
    mujoco.mju_euler2Quat(rotation, np.array([roll, pitch, yaw]), 'xyz')
    offset = np.array([x, y, z])
    parent = pose.get('relative_to')
    if parent is None:
        return offset, rotation
    parent_offset, parent_rotation = frames[parent]
    relative, combined = np.empty(3), np.empty(4)
    mujoco.mju_rotVecQuat(relative, offset, parent_rotation)
    mujoco.mju_mulQuat(combined, parent_rotation, rotation)
    return parent_offset + relative, combined


def _geometry(spec, model_dir, geometry):
    box = geometry.findtext('box/size')
    if box:
        return {'type': mujoco.mjtGeom.mjGEOM_BOX, 'size': np.array(_numbers(box)) / 2}
    cylinder = geometry.find('cylinder')
    if cylinder is not None:
        return {'type': mujoco.mjtGeom.mjGEOM_CYLINDER,
                'size': [float(cylinder.findtext('radius')), float(cylinder.findtext('length')) / 2, 0]}
    uri = geometry.findtext('mesh/uri')
    if uri and uri.startswith(f'model://{model_dir.name}/'):
        mesh = (model_dir.parent / uri.removeprefix('model://')).resolve(strict=True)
        name = f'tabletop_{model_dir.name}_{mesh.stem}'
        if spec.mesh(name) is None:
            spec.add_mesh(name=name, file=str(mesh))
        return {'type': mujoco.mjtGeom.mjGEOM_MESH, 'meshname': name}
    raise ValueError(f'Unsupported tabletop geometry in {model_dir.name}')


def _add_prop(spec, model, frames, model_dir, *, placement=None):
    name = model.get('name')
    links = model.findall('link')
    if len(links) != 1:
        raise ValueError(f'Tabletop asset {name} needs a single link')
    link = links[0]
    position, rotation = _transform(model if placement is None else placement, frames)
    body = spec.worldbody.add_body(name=name, pos=position, quat=rotation)
    if model.findtext('static') != 'true':
        body.add_freejoint(name=f'{name}_free')
        inertial = link.find('inertial')
        body.mass = float(inertial.findtext('mass'))
        body.ipos = [0., 0., 0.]
        body.inertia = [float(inertial.findtext(f'inertia/{axis}')) for axis in ('ixx', 'iyy', 'izz')]
        body.explicitinertial = True

    for frame in model.findall('frame'):
        # The task uses the table's top-surface frame for object placement.
        local_position, local_rotation = _transform(frame, {})
        offset, quat = np.empty(3), np.empty(4)
        mujoco.mju_rotVecQuat(offset, local_position, rotation)
        mujoco.mju_mulQuat(quat, rotation, local_rotation)
        frames[f'{name}::{frame.get("name")}'] = (position + offset, quat)

    geometry_body = body
    if link.find('pose') is not None:
        pos, quat = _transform(link, {})
        geometry_body = body.add_body(name=f'{name}_{link.get("name")}', pos=pos, quat=quat)
    for tag in ('visual', 'collision'):
        for element in link.findall(tag):
            pos, quat = _transform(element, {})
            visual = tag == 'visual'
            floor = name == 'floor'
            rgba = (_numbers(element.findtext('material/diffuse', '0.43 0.23 0.12 1'))
                    if visual else [0., 0., 0., 0.])
            friction = float(element.findtext('surface/friction/ode/mu', '0.8'))
            geometry_body.add_geom(
                name=f'{name}_{element.get("name")}', pos=pos, quat=quat, rgba=rgba,
                # The planar drive handles ground motion. The floor still catches props.
                contype=0 if visual else 4 if floor else 1,
                conaffinity=0 if visual else 1 if floor else 7,
                friction=[friction, .005, .0001], **_geometry(spec, model_dir, element.find('geometry')),
            )


def add_tabletop(spec, scene, seed, models_dir):
    world = scene.world(seed).find('world')
    spec.option.gravity = _numbers(world.findtext('gravity', '0 0 -9.80665'))
    frames = {}
    for model in world.findall('model'):
        _add_prop(spec, model, frames, models_dir / model.get('name'))
    for include in world.findall('include'):
        name = Path(include.findtext('uri')).name
        model_dir = models_dir / name
        model = ET.parse(model_dir / 'model.sdf').find('model')
        if alias := include.findtext('name'):
            model.set('name', alias)
        _add_prop(spec, model, frames, model_dir, placement=include)

    directional = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    spec.worldbody.add_light(name='tabletop_key', pos=[1., -1., 2.],
                             dir=[-.5, .25, -1.], type=directional)
    spec.worldbody.add_light(name='tabletop_fill', pos=[-.5, 1., 1.5],
                             dir=[.25, -.4, -1.], type=directional, castshadow=False)
