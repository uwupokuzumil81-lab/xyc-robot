"""Launch a configured Gazebo scene with ROS 2 control."""

from pathlib import Path
from secrets import randbits
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    EmitEvent,
    ExecuteProcess,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit, OnShutdown
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from xyc.contracts import CAMERAS
from xyc_sim.gazebo.backend.description import simulation_description
from xyc_sim.common.scene import DEFAULT_SCENE, SIM_ASSETS, load_scene


CONTROLLERS = (
    'left_arm_controller', 'right_arm_controller',
    'left_gripper_controller', 'right_gripper_controller',
    'lift_controller', 'base_controller',
)


def launch_simulation(context):
    gazebo_share = Path(get_package_share_directory('xyc_gazebo'))
    description_share = Path(get_package_share_directory('xyc_description'))
    scene_name = LaunchConfiguration('scene').perform(context)
    scene = load_scene(scene_name)
    urdf = description_share / 'urdf' / 'alohamini2pro.urdf'
    seed_value = LaunchConfiguration('seed').perform(context)
    seed = int(seed_value) if seed_value else randbits(32)
    cameras = LaunchConfiguration('cameras').perform(context) == 'true'
    camera_fps = int(LaunchConfiguration('camera_fps').perform(context)) if cameras else None
    if cameras and not 1 <= camera_fps <= 30:
        raise ValueError('camera_fps must be an integer in 1..30')
    assets = TemporaryDirectory(prefix='xyc-gazebo-')
    runtime_dir = Path(assets.name)
    world = runtime_dir / scene.source.name
    tree = scene.world(seed)
    world_node = tree.find('world')
    if cameras and world_node.find('./plugin[@name="gz::sim::systems::Sensors"]') is None:
        sensors = ET.SubElement(world_node, 'plugin', filename='gz-sim-sensors-system',
                                name='gz::sim::systems::Sensors')
        ET.SubElement(sensors, 'render_engine').text = 'ogre2'
    tree.write(world, encoding='utf-8', xml_declaration=True)
    bridge_config = runtime_dir / 'bridge.yaml'
    bridge_template = (gazebo_share / 'config' / 'bridge.yaml').read_text(encoding='utf-8')
    bridge_config.write_text(bridge_template.replace('{world}', scene.world_name), encoding='utf-8')
    robot_description, wheel_limit = simulation_description(
        urdf, runtime_dir / 'collisions', gazebo_share / 'config' / 'ros2_controllers.yaml', camera_fps,
    )
    control_plugins = Path(get_package_prefix('gz_ros2_control')) / 'lib'

    gz_command = ['gz', 'sim', '-r']
    if LaunchConfiguration('headless').perform(context) == 'true':
        gz_command.append('-s')
        if cameras:
            gz_command.append('--headless-rendering')
    gazebo = ExecuteProcess(
        cmd=[*gz_command, str(world)],
        name='gazebo',
        output='screen',
        on_exit=[EmitEvent(event=Shutdown(reason='Gazebo exited'))],
    )
    spawn = Node(
        package='ros_gz_sim',
        executable='create',
        namespace='sim',
        arguments=[
            '-world', scene.world_name,
            '-name', 'alohamini2pro',
            '-topic', '/sim/robot_description',
        ],
        output='screen',
    )
    controllers = Node(
        package='controller_manager',
        executable='spawner',
        namespace='sim',
        arguments=[
            *CONTROLLERS,
            '--controller-manager', '/sim/controller_manager',
            '--controller-manager-timeout', '30',
            '--switch-timeout', '15',
        ],
        output='screen',
    )
    mobile_base = Node(
        package='xyc_gazebo',
        executable='mobile_base_node',
        namespace='sim',
        parameters=[{'max_wheel_rad_s': wheel_limit}],
        output='screen',
    )

    def start_controllers(event, context):
        if context.is_shutdown:
            return []
        if event.returncode != 0:
            return [EmitEvent(event=Shutdown(reason='AlohaMini spawn failed'))]
        return [controllers]

    def start_mobile_base(event, context):
        if context.is_shutdown:
            return []
        if event.returncode != 0:
            return [EmitEvent(event=Shutdown(reason='Simulated controllers failed to start'))]
        return [mobile_base]

    return [
        LogInfo(msg=f'Gazebo scene: {scene_name} | seed: {seed}'),
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', str(SIM_ASSETS / 'models')),
        AppendEnvironmentVariable('GZ_SIM_SYSTEM_PLUGIN_PATH', str(control_plugins)),
        RegisterEventHandler(OnShutdown(on_shutdown=lambda _event, _context: assets.cleanup())),
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=start_controllers)),
        RegisterEventHandler(OnProcessExit(target_action=controllers, on_exit=start_mobile_base)),
        RegisterEventHandler(OnProcessExit(
            target_action=mobile_base, on_exit=[EmitEvent(event=Shutdown(reason='Mobile base exited'))],
        )),
        gazebo,
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            namespace='sim',
            parameters=[{'robot_description': robot_description, 'use_sim_time': True}],
            remappings=[
                ('/clock', '/sim/clock'), ('/tf', '/sim/tf'), ('/tf_static', '/sim/tf_static'),
                ('joint_states', 'kinematic_joint_states'),
            ],
            output='screen',
        ),
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            namespace='sim',
            parameters=[{'config_file': str(bridge_config)}],
            output='screen',
        ),
        *([Node(
            package='ros_gz_bridge', executable='parameter_bridge', name='camera_bridge',
            namespace='sim', arguments=[
                f'/sim/camera/{name}/image_raw@sensor_msgs/msg/Image[gz.msgs.Image' for name in CAMERAS],
            output='screen',
        )] if cameras else []),
        spawn,
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'scene', default_value=DEFAULT_SCENE,
            description='Scene configuration name under the shared simulation assets.',
        ),
        DeclareLaunchArgument(
            'headless', default_value='false', choices=['true', 'false'],
            description='Run Gazebo without the graphical client.',
        ),
        DeclareLaunchArgument(
            'seed', default_value='',
            description='Integer seed for object placement; empty chooses a fresh seed.',
        ),
        DeclareLaunchArgument(
            'cameras', default_value='false', choices=['true', 'false'],
            description='Render and publish the four camera feeds used for dataset capture.',
        ),
        DeclareLaunchArgument(
            'camera_fps', default_value='30', description='Simulated frames per second per camera.',
        ),
        OpaqueFunction(function=launch_simulation),
    ])
