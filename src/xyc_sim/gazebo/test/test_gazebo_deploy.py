from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from xyc.contracts import CAMERAS
from xyc.observation import AlignedObservation, CameraFrame
from xyc_sim.gazebo import deploy
from xyc_sim.gazebo.backend.robot import AcknowledgedCommand


@pytest.fixture
def runtime(monkeypatch):
    node = Mock()
    node.get_clock.return_value.now.return_value = SimpleNamespace(nanoseconds=1_000_000_000)
    robot = Mock(state_stamp_ns=0)
    monkeypatch.setattr(deploy, 'SimRobot', Mock(return_value=robot))
    monkeypatch.setattr(deploy.rclpy, 'spin_once', Mock())
    return deploy.GazeboRuntime(node)


def observation(camera_ns, state_ns):
    return AlignedObservation(
        camera_ns, tuple(CameraFrame(camera_ns, b'test') for _ in CAMERAS), (0.,) * 18,
        (state_ns,) * 18, ('a', 'b'), ('sim', 'sim'), 0., max(camera_ns, state_ns),
    )


def test_capture_requires_camera_and_joint_feedback_after_command_ack(runtime):
    runtime.after_ns = 950_000_000
    runtime.buffer = Mock(fps=30)
    runtime.buffer.pick.side_effect = [
        observation(950_000_000, 960_000_000),
        observation(960_000_000, 950_000_000),
        observation(980_000_000, 975_000_000),
    ]
    sample = runtime.capture(.1)
    assert sample['source_clock'] == 'gazebo_ros'
    assert sample['source_time_ns'] == 980_000_000
    assert min(sample['state_stamps_ns']) == 975_000_000
    assert runtime.buffer.pick.call_count == 3


def test_capture_skips_stale_camera_even_with_recent_joint_feedback(runtime):
    runtime.buffer = Mock(fps=30)
    runtime.buffer.pick.side_effect = [observation(882_000_000, 940_000_000),
                                       observation(980_000_000, 975_000_000)]
    assert runtime.capture(.1)['source_time_ns'] == 980_000_000
    assert runtime.buffer.pick.call_count == 2


def command():
    return {'arm_position_normalized': [10.] * 14,
            'mobile_command': {'lift': 0., 'x': 1., 'y': -1., 'yaw': 0.}}


def test_expired_command_is_never_sent(runtime):
    runtime.frame_ns = 850_000_000
    with pytest.raises(TimeoutError, match='expired before dispatch'):
        runtime.dispatch(command(), sequence=1, valid_for_s=.25)
    runtime.robot.send.assert_not_called()
    assert not runtime.started


def test_dispatch_uses_common_robot_and_updates_observation_barrier(runtime):
    runtime.frame_ns = 990_000_000
    runtime.interval = .033
    action = [10.] * 14 + [0., 1., -1., 0.]
    runtime.robot.take_acknowledged_command.return_value = AcknowledgedCommand(
        action, 1_000_000_000, 1_010_000_000, 1_020_000_000,
    )
    result = runtime.dispatch(command(), sequence=1, valid_for_s=.25)
    runtime.robot.send.assert_called_once_with(runtime.node.get_clock().now(), action, .033)
    assert result.accepted is True
    assert result.source_time_ns == runtime.after_ns == 1_020_000_000


def test_uncertain_dispatch_can_still_enter_confirmed_hold(runtime):
    runtime.frame_ns = 990_000_000
    runtime.robot.take_acknowledged_command.side_effect = [
        TimeoutError('Gazebo target was not confirmed by: base'),
        AcknowledgedCommand([0.] * 18, 1_000_000_000, 1_010_000_000, 1_010_000_000),
    ]
    with pytest.raises(TimeoutError, match='not confirmed by: base'):
        runtime.dispatch(command(), sequence=1, valid_for_s=.25)
    runtime.fault_stop()
    runtime.robot.hold.assert_called_once_with(runtime.node.get_clock().now())
