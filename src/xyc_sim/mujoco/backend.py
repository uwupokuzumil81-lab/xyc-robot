"""MuJoCo implementation of XYC camera observations and robot control."""

import math
from time import monotonic, sleep
from uuid import uuid4
from xml.etree import ElementTree as ET

import cv2
import mujoco
import numpy as np

from xyc.contracts import CAMERAS
from xyc.observation import AlignedObservation, CameraFrame
from xyc.paths import project_root
from xyc.robot.profile import robot_profile
from xyc.runtime.policy_executor import CommandResult
from ..common.robot import (
    ARM_JOINTS, BASE_Z, CAMERA_HFOV, CAMERA_MOUNTS, LIFT_JOINT, PLANAR_AXES, PLANAR_JOINTS,
    WHEEL_JOINTS, SimCoordinates, base_velocity_targets, joint_velocity_limits, simulation_geometry,
)
from ..common.scene import SIM_ASSETS, ObjectPositions, load_scene
from .tabletop import add_tabletop


POSITION_JOINTS = (*ARM_JOINTS, LIFT_JOINT)
VELOCITY_JOINTS = (*PLANAR_JOINTS, *WHEEL_JOINTS)


def _add_robot_interfaces(spec):
    # Resolve tangential contact more firmly so the jaws can carry a block under gravity.
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 3.
    base = spec.body('base_link')
    base.pos[2] += BASE_Z
    for name, axis in zip(PLANAR_JOINTS, PLANAR_AXES, strict=True):
        kind = mujoco.mjtJoint.mjJNT_HINGE if axis[2] else mujoco.mjtJoint.mjJNT_SLIDE
        base.add_joint(name=name, type=kind, axis=axis)
    for body in spec.bodies[1:]:
        body.gravcomp = 1.
    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            # Collide with tabletop objects. Planar wheel motion follows the shared kinematics.
            geom.contype = 2
            geom.conaffinity = 1
            geom.rgba[3] = 0.
    for name in (*POSITION_JOINTS, *VELOCITY_JOINTS):
        actuator = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        if name in POSITION_JOINTS:
            spec.joint(name).armature = .015
            actuator.set_to_position(kp=1200. if name == LIFT_JOINT else 140., dampratio=1.,
                                     inheritrange=True)
        else:
            actuator.set_to_velocity(kv=2500. if name in PLANAR_JOINTS else 12.)

    height, width = robot_profile().image_size
    fovy = math.degrees(2 * math.atan(math.tan(CAMERA_HFOV / 2) * height / width))
    for name, (link, offset, yaw) in CAMERA_MOUNTS.items():
        # Cameras look along -Z in MuJoCo. Match the SDF optical axes in the same URDF mount.
        x, y = math.cos(yaw), math.sin(yaw)
        spec.body(link).add_camera(name=name, pos=[0., 0., offset], fovy=fovy,
                                   xyaxes=[y, -x, 0., -x, -y, 0.], resolution=[width, height])
    spec.visual.global_.offwidth = width
    spec.visual.global_.offheight = height


class MuJoCoRobot:
    def __init__(self, scene, seed, *, fps=30):
        if fps not in range(1, 31):
            raise ValueError('Simulation FPS must be an integer between 1 and 30')
        self.fps = int(fps)
        source = project_root() / 'ros_ws' / 'src'
        urdf = source / 'xyc_description' / 'urdf' / 'alohamini2pro.urdf'
        self.description = urdf.read_text()
        self.coordinates = SimCoordinates(self.description, source='mujoco')
        joints = ET.fromstring(self.description)
        velocity = joint_velocity_limits(joints, (*POSITION_JOINTS, *WHEEL_JOINTS))
        self.geometry = simulation_geometry(min(velocity[name] for name in WHEEL_JOINTS))
        self.position_rate = np.array([velocity[name] for name in POSITION_JOINTS])
        self.spec = mujoco.MjSpec.from_file(str(urdf))
        _add_robot_interfaces(self.spec)
        add_tabletop(self.spec, load_scene(scene), seed, SIM_ASSETS / 'models')
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        names = (*POSITION_JOINTS, *PLANAR_JOINTS)
        self.qpos = {name: int(self.model.joint(name).qposadr[0]) for name in names}
        self.dofs = {name: int(self.model.joint(name).dofadr[0]) for name in names}
        self.position_ids = [self.model.actuator(name).id for name in POSITION_JOINTS]
        self.velocity_ids = [self.model.actuator(name).id for name in VELOCITY_JOINTS]
        self.position_qpos = [self.qpos[name] for name in POSITION_JOINTS]
        self.position_goal = self.data.qpos[self.position_qpos].copy()
        self.lift_goal = self.position_goal[-1]
        self.lift_direction = 0.
        self.step_count = 0
        self.tick = 0
        self.viewer = self.renderer = self._observation = None
        self.next_capture = 0.
        self.started = False
        self.session = 'mujoco-' + uuid4().hex
        self.height, self.width = robot_profile().image_size
        self.jpeg_quality = {name: [cv2.IMWRITE_JPEG_QUALITY, robot_profile().cameras[name]['jpeg_quality']]
                             for name in CAMERAS}
        mujoco.mj_forward(self.model, self.data)
        self.apply(self.hold_action())

    @property
    def stamp_ns(self):
        return round(self.data.time * 1e9)

    def state(self):
        positions = {name: float(self.data.qpos[index]) for name, index in self.qpos.items()}
        velocities = {name: float(self.data.qvel[index]) for name, index in self.dofs.items()}
        arms, mobile = self.coordinates.state(positions, velocities)
        return [*arms, *mobile]

    def hold_action(self):
        return [*self.state()[:14], 0., 0., 0., 0.]

    def tabletop_poses(self, names):
        return ObjectPositions(self.stamp_ns, {name: tuple(map(float, self.data.body(name).xpos)) for name in names})

    def observe(self):
        if self._observation is not None:
            return self._observation
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        stamp = self.stamp_ns
        frames = []
        for name in CAMERAS:
            self.renderer.update_scene(self.data, camera=name)
            rgb = self.renderer.render()
            ok, jpeg = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), self.jpeg_quality[name])
            if not ok:
                raise RuntimeError(f'Failed to encode the MuJoCo {name} camera')
            frames.append(CameraFrame(stamp, jpeg.tobytes()))
        self._observation = AlignedObservation(
            stamp, tuple(frames), tuple(self.state()), (stamp,) * 18, tuple(self.coordinates.ids),
            (self.session,) * 2, 0., stamp, (stamp, stamp), stamp,
        )
        return self._observation

    def capture(self, _timeout):
        # RTC uses the same wall-clock cadence as Gazebo. The physics state only
        # advances when an action is dispatched, including during startup.
        delay = self.next_capture - monotonic()
        if delay > 0:
            sleep(delay)
        if self.viewer is not None and not self.viewer.is_running():
            raise KeyboardInterrupt
        started = monotonic()
        observation = self.observe()
        self.next_capture = started + 1. / self.fps
        return observation.live_sample(source_clock='mujoco', now_ns=self.stamp_ns,
                                       elapsed_s=monotonic() - started)

    def apply(self, action):
        wanted, self.lift_direction, velocity = self.coordinates.action_targets(
            action, lift_position=float(self.data.qpos[self.qpos[LIFT_JOINT]]), lift_goal=self.lift_goal,
            lift_direction=self.lift_direction, interval=1. / self.fps,
        )
        self.lift_goal = wanted[LIFT_JOINT]
        target = np.array([wanted[name] for name in POSITION_JOINTS])
        vx, vy, yaw = self.geometry.constrain_body_velocity(*velocity)
        heading = self.data.qpos[self.qpos[PLANAR_JOINTS[2]]]
        self.data.ctrl[self.velocity_ids] = base_velocity_targets(self.geometry, heading, vx, vy, yaw)
        self.tick += 1
        dt = self.model.opt.timestep
        stop_at = round(self.tick / self.fps / dt)
        delta = self.position_rate * dt
        while self.step_count < stop_at:
            self.position_goal += np.clip(target - self.position_goal, -delta, delta)
            self.data.ctrl[self.position_ids] = self.position_goal
            mujoco.mj_step(self.model, self.data)
            self.step_count += 1
        # mj_step integrates qpos after computing world poses. Refresh them for this tick.
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise RuntimeError('MuJoCo returned non-finite joint feedback')
        self._observation = None
        if self.viewer is not None:
            self.viewer.sync()

    def dispatch(self, command, *, sequence, valid_for_s, before_send=None):
        deadline = monotonic() + valid_for_s
        if before_send is not None and not before_send():
            return None
        if monotonic() >= deadline:
            raise TimeoutError('MuJoCo action expired before dispatch')
        mobile = command['mobile_command']
        self.started = True
        self.apply([*command['arm_position_normalized'], *(mobile[key] for key in ('lift', 'x', 'y', 'yaw'))])
        return CommandResult(accepted=True, command_id=str(sequence), source_time_ns=self.stamp_ns,
                             source_clock='mujoco', feedback_state=self.state(),
                             feedback_time_ns=self.stamp_ns, feedback_clock='mujoco')

    def stop(self):
        self.position_goal[:] = self.data.qpos[self.position_qpos]
        self.data.ctrl[self.position_ids] = self.position_goal
        self.data.ctrl[self.velocity_ids] = 0.

    fault_stop = stop

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
