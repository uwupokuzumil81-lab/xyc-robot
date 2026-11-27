"""Build the AlohaMini robot description used by Gazebo."""

from xml.etree import ElementTree as ET

from xyc.contracts import CAMERAS
from xyc.robot.profile import robot_profile

from .collision_mesh import collision_stl
from xyc_sim.common.robot import (
    BASE_Z, CAMERA_HFOV, CAMERA_MOUNTS, PLANAR_AXES, PLANAR_JOINTS, WHEEL_JOINTS, joint_velocity_limits,
)


def add_planar_base(robot):
    # Follow the AlohaMini simulator's fixed-height planar base model.
    ET.SubElement(robot, 'link', name='world')
    links = ('base_motion_root', 'base_x_link', 'base_y_link', 'base_link')
    for name in links[:-1]:
        inertial = ET.SubElement(ET.SubElement(robot, 'link', name=name), 'inertial')
        ET.SubElement(inertial, 'mass', value='0.001')
        ET.SubElement(inertial, 'inertia', ixx='1e-6', iyy='1e-6', izz='1e-6',
                      ixy='0', ixz='0', iyz='0')
    mount = ET.SubElement(robot, 'joint', name='world_to_base_motion', type='fixed')
    ET.SubElement(mount, 'parent', link='world')
    ET.SubElement(mount, 'child', link=links[0])
    ET.SubElement(mount, 'origin', xyz=f'0 0 {BASE_Z}')
    for i, (name, axis) in enumerate(zip(PLANAR_JOINTS, PLANAR_AXES, strict=True)):
        kind = 'prismatic' if i < 2 else 'continuous'
        joint = ET.SubElement(robot, 'joint', name=name, type=kind)
        ET.SubElement(joint, 'parent', link=links[i])
        ET.SubElement(joint, 'child', link=links[i+1])
        ET.SubElement(joint, 'axis', xyz=' '.join(map(str, axis)))
        limit = ET.SubElement(joint, 'limit', effort='500', velocity='1.0')
        if kind == 'prismatic':
            limit.attrib.update(lower='-20', upper='20')


def add_simulation_control(robot, controller_config):
    add_planar_base(robot)
    # Match the upstream demo's ideal actuators on the robot.
    for link in robot.findall('link'):
        if link.attrib['name'] != 'world':
            reference = ET.SubElement(robot, 'gazebo', reference=link.attrib['name'])
            ET.SubElement(reference, 'gravity').text = 'false'

    control = ET.SubElement(robot, 'ros2_control', name='AlohaMiniGazeboSystem', type='system')
    hardware = ET.SubElement(control, 'hardware')
    ET.SubElement(hardware, 'plugin').text = 'gz_ros2_control/GazeboSimSystem'

    gazebo = ET.SubElement(robot, 'gazebo')
    states = ET.SubElement(
        gazebo, 'plugin',
        filename='gz-sim-joint-state-publisher-system',
        name='gz::sim::systems::JointStatePublisher',
    )
    ET.SubElement(states, 'topic').text = '/model/alohamini2pro/joint_state'
    ET.SubElement(states, 'update_rate').text = '30'
    for joint in robot.findall('joint'):
        joint_type = joint.attrib['type']
        if joint_type == 'fixed':
            continue
        name = joint.attrib['name']
        ET.SubElement(states, 'joint_name').text = name
        interface = ET.SubElement(control, 'joint', name=name)
        # The lift and arms use absolute position. The rolling joints and
        # planar axes use velocity.
        command = 'velocity' if name in PLANAR_JOINTS or joint_type == 'continuous' else 'position'
        ET.SubElement(interface, 'command_interface', name=command)
        position = ET.SubElement(interface, 'state_interface', name='position')
        ET.SubElement(position, 'param', name='initial_value').text = '0.0'
        ET.SubElement(interface, 'state_interface', name='velocity')

    plugin = ET.SubElement(
        gazebo, 'plugin',
        filename='libgz_ros2_control-system.so',
        name='gz_ros2_control::GazeboSimROS2ControlPlugin',
    )
    ET.SubElement(plugin, 'parameters').text = str(controller_config)
    ET.SubElement(plugin, 'hold_joints').text = 'true'
    ros = ET.SubElement(plugin, 'ros')
    ET.SubElement(ros, 'namespace').text = '/sim'
    ET.SubElement(ros, 'remapping').text = '/clock:=/sim/clock'


def add_cameras(robot, camera_fps):
    height, width = robot_profile().image_size
    for name in CAMERAS:
        link, lens_offset, yaw = CAMERA_MOUNTS[name]
        gazebo = ET.SubElement(robot, 'gazebo', reference=link)
        sensor = ET.SubElement(gazebo, 'sensor', name=name, type='camera')
        # The housing lens looks along link +Z. Gazebo cameras look along sensor +X.
        ET.SubElement(sensor, 'pose').text = f'0 0 {lens_offset} 0 -1.57079632679 {yaw}'
        ET.SubElement(sensor, 'topic').text = f'/sim/camera/{name}/image_raw'
        ET.SubElement(sensor, 'update_rate').text = str(camera_fps)
        ET.SubElement(sensor, 'always_on').text = 'true'
        camera = ET.SubElement(sensor, 'camera')
        ET.SubElement(camera, 'horizontal_fov').text = str(CAMERA_HFOV)
        image = ET.SubElement(camera, 'image')
        ET.SubElement(image, 'width').text = str(width)
        ET.SubElement(image, 'height').text = str(height)
        ET.SubElement(image, 'format').text = 'R8G8B8'
        clip = ET.SubElement(camera, 'clip')
        ET.SubElement(clip, 'near').text = '0.01'
        ET.SubElement(clip, 'far').text = '5.0'


def simulation_description(urdf_path, collision_directory, controller_config, camera_fps=None):
    robot = ET.parse(urdf_path).getroot()
    collision_meshes = set(robot.findall('./link/collision/geometry/mesh'))
    for mesh in robot.iter('mesh'):
        # The spawner receives XML over ROS, so relative paths lose their file context.
        path = (urdf_path.parent / mesh.attrib['filename']).resolve(strict=True)
        if mesh in collision_meshes and path.suffix.lower() == '.obj':
            # DART expects per-triangle normals on collision meshes.
            path = collision_stl(path, collision_directory)
        mesh.set('filename', path.as_uri())

    wheel_limit = min(joint_velocity_limits(robot, WHEEL_JOINTS).values())
    add_simulation_control(robot, controller_config)
    if camera_fps is not None:
        add_cameras(robot, camera_fps)
    return ET.tostring(robot, encoding='unicode'), wheel_limit
