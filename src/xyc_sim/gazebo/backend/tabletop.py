"""Read tabletop object positions from Gazebo Transport."""

from xyc_sim.common.scene import ObjectPositions


class GazeboTabletopPoses:
    def __init__(self, world_name, names):
        from gz.msgs10.pose_v_pb2 import Pose_V
        from gz.transport13 import Node

        self.latest = None
        self.names = frozenset(names)
        self.transport = Node()
        if not self.transport.subscribe(Pose_V, f'/world/{world_name}/pose/info', self._on_poses):
            raise RuntimeError(f'Could not subscribe to Gazebo poses for {world_name}')

    def _on_poses(self, message):
        positions = {pose.name: (pose.position.x, pose.position.y, pose.position.z)
                     for pose in message.pose if pose.name in self.names}
        if self.names == positions.keys():
            stamp = message.header.stamp
            self.latest = ObjectPositions(stamp.sec * 1_000_000_000 + stamp.nsec, positions)
