# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

from __future__ import annotations

import logging
from enum import IntEnum
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import quaternion as qt
from mujoco import MjsBody, mjtJoint

from tbp.monty.frameworks.actions.actions import (
    LookDown,
    LookUp,
    MoveForward,
    MoveTangentially,
    OrientHorizontal,
    OrientVertical,
    SetAgentPose,
    SetSensorRotation,
    SettleOnSurface,
    TurnLeft,
    TurnRight,
)
from tbp.monty.frameworks.agents import AgentID
from tbp.monty.frameworks.models.abstract_monty_classes import (
    AgentObservations,
)
from tbp.monty.frameworks.models.motor_system_state import AgentState, SensorState
from tbp.monty.frameworks.sensors import Resolution2D, SensorConfig, SensorID
from tbp.monty.geometry import Rotation
from tbp.monty.math import IDENTITY_QUATERNION, ZERO_VECTOR, QuaternionWXYZ, VectorXYZ
from tbp.monty.observations import SensorObservation
from tbp.monty.simulators.mujoco.surface_reflex import RayCastSurfaceReflex

if TYPE_CHECKING:
    from tbp.monty.simulators.mujoco.simulator import MuJoCoSimulator


logger = logging.getLogger(__name__)

# The default horizontal field of view value for zoom 1.0
# This value needs to stay in sync with the value in the `DepthTo3DLocations` transform.
# TODO: Make this configurable
DEFAULT_CAMERA_FOVH: float = 90.0

# The sensor a SurfaceAgent keeps on the surface, unless configured otherwise.
DEFAULT_SURFACE_SENSOR_ID = SensorID("patch")


def zoom_fovy(base_fovh: float, resolution: Resolution2D, zoom: float) -> float:
    """Calculate the vertical field of view for a given zoom level and resolution.

    This helper function takes the base horizontal field of view along with the
    resolution and requested zoom level and returns the correct vertical field of
    view angle for that zoom level.

    MuJoCo only allows us to set the vertical field of view for a camera, and
    DepthTo3DLocations uses horizontal field of view.

    Returns:
        zoomed vertical field of view angle in degrees.
    """
    resolution_ratio = resolution.height / resolution.width
    base_fovh_radians = np.deg2rad(base_fovh)
    zoom_fovy_radians = 2 * np.arctan2(
        resolution_ratio * np.tan(base_fovh_radians / 2.0), zoom
    )
    return np.rad2deg(zoom_fovy_radians)


class Axis(IntEnum):
    """Axis for the purposes of local movement."""

    # Values map to indices in a rotation matrix
    X = 0
    Y = 1
    Z = 2


class Agent(Protocol):
    """Protocol for an agent that interacts with an environment."""

    id: AgentID

    @property
    def observations(self) -> AgentObservations:
        """Returns the current observations of the sensors coupled to this agent."""

    @property
    def state(self) -> AgentState:
        """Returns the current proprioceptive state of the agent."""

    def reset(self) -> None:
        """Resets the agent to its initial state."""


class Embodiment(Agent):
    """The embodiment of an agent inside the simulator.

    These are responsible for positioning a collection of sensors, moving and
    reorienting them in the environment, and returning observations and
    proprioceptive state.

    To create an agent that responds to various Actions, create a class that
    contains an instance of Embodiment, and have it interact with its Embodiment
    to affect the environment.
    """

    def __init__(
        self,
        simulator: MuJoCoSimulator,
        agent_id: AgentID,
        sensor_configs: dict[SensorID, SensorConfig],
        position: VectorXYZ = ZERO_VECTOR,
        rotation: QuaternionWXYZ = IDENTITY_QUATERNION,
    ):
        self.id = agent_id
        self.sim = simulator

        self._initial_position = position
        self._initial_rotation = rotation
        self._sensor_configs = sensor_configs

        # Create agent and sensors in MuJoCo
        agent_body: MjsBody = self.sim.spec.worldbody.add_body(
            name=agent_id,
            pos=position,
            quat=rotation,
            # Needed to use joints
            mass=1.0,
            inertia=(1.0, 1.0, 1.0),
        )
        self.agent_joint = agent_body.add_freejoint()

        self.sensor_body_id = f"{agent_id}.sensor"
        sensor_body: MjsBody = agent_body.add_body(
            name=self.sensor_body_id,
            pos=ZERO_VECTOR,
            quat=IDENTITY_QUATERNION,
            mass=1.0,
            inertia=(1.0, 1.0, 1.0),
        )
        self.pitch_joint = sensor_body.add_joint(
            type=mjtJoint.mjJNT_HINGE, axis=(1, 0, 0)
        )

        for sensor_id, sensor_cfg in self._sensor_configs.items():
            sensor_body.add_camera(
                name=f"{self.id}.{sensor_id}",
                pos=sensor_cfg.position,
                quat=sensor_cfg.rotation,
                # Camera resolution isn't used in MuJoCo, so we're not setting it.
                fovy=zoom_fovy(
                    base_fovh=DEFAULT_CAMERA_FOVH,
                    resolution=sensor_cfg.resolution,
                    zoom=sensor_cfg.zoom,
                ),
            )

    @property
    def position(self) -> VectorXYZ:
        # MuJoCo stores coordinates in an array-like structure that has
        # to be indexed into to pull out the relevant values. Because the
        # `sim.model` could change due to a recompile in the simulator,
        # e.g. after adding a new object to the scene, we need to look up
        # the "address" each time.
        qpos_addr = self.sim.model.jnt_qposadr[self.agent_joint.id]
        return cast("VectorXYZ", tuple(self.sim.data.qpos[qpos_addr : qpos_addr + 3]))

    @position.setter
    def position(self, position: VectorXYZ) -> None:
        qpos_addr = self.sim.model.jnt_qposadr[self.agent_joint.id]
        self.sim.data.qpos[qpos_addr : qpos_addr + 3] = np.array(position)

    @property
    def rotation(self) -> QuaternionWXYZ:
        qpos_addr = self.sim.model.jnt_qposadr[self.agent_joint.id]
        return cast(
            "QuaternionWXYZ", tuple(self.sim.data.qpos[qpos_addr + 3 : qpos_addr + 7])
        )

    @rotation.setter
    def rotation(self, rotation: QuaternionWXYZ) -> None:
        qpos_addr = self.sim.model.jnt_qposadr[self.agent_joint.id]
        self.sim.data.qpos[qpos_addr + 3 : qpos_addr + 7] = np.array(rotation)

    @property
    def _sensor_pitch(self) -> float:
        qpos_addr = self.sim.model.jnt_qposadr[self.pitch_joint.id]
        return np.rad2deg(self.sim.data.qpos[qpos_addr])

    @_sensor_pitch.setter
    def _sensor_pitch(self, pitch_degrees: float) -> None:
        pitch_rads = np.deg2rad(pitch_degrees)
        qpos_addr = self.sim.model.jnt_qposadr[self.pitch_joint.id]
        self.sim.data.qpos[qpos_addr] = pitch_rads

    @property
    def observations(self) -> AgentObservations:
        obs = AgentObservations()
        for sensor_id, sensor_cfg in self._sensor_configs.items():
            renderer = self.sim.renderer_for_res(sensor_cfg.resolution)
            renderer.update_scene(self.sim.data, camera=f"{self.id}.{sensor_id}")
            # MuJoCo only renders RGB image data. Monty currently expects RGBA, so
            # we need to add an alpha channel. We're setting it to a fully opaque
            # value, since a camera should always return opaque pixel values for
            # every location.
            rgb_data = renderer.render()
            rgba_data = np.dstack(
                [rgb_data, np.full(rgb_data.shape[:2], 255, dtype=rgb_data.dtype)]
            )

            renderer.enable_depth_rendering()
            depth_data = renderer.render()
            renderer.disable_depth_rendering()

            if not sensor_cfg.semantic:
                obs[sensor_id] = SensorObservation(
                    depth=depth_data,
                    rgba=rgba_data,
                )
                continue

            renderer.enable_segmentation_rendering()
            semantic_data = renderer.render()
            renderer.disable_segmentation_rendering()

            # MuJoCo's segmentation rendering returns (object_id, object_type) for
            # each pixel, and we only care about object_id.
            semantic_data = semantic_data[:, :, 0]
            # We need to map the values to semantic IDs that have been assigned
            # to the objects before we can return it.
            semantic_data = np.vectorize(
                # Get the semantic ID if it has a mapping, otherwise leave it alone.
                lambda x: self.sim.id_to_semantic_id.get(x, x)
            )(semantic_data)

            obs[sensor_id] = SensorObservation(
                depth=depth_data,
                rgba=rgba_data,
                semantic=semantic_data,
            )
        return obs

    @property
    def state(self) -> AgentState:
        # Calculate sensor position and rotation relative to the agent.
        # Rotation is shared since it's from the sensor body containing all the
        # sensors, while individual sensor positions are calculated separately below.
        # Note: the sensor body position and rotation is returned relative to world
        # coordinates from the simulator.
        sensor_body_rot = Rotation.from_quat(
            self.sim.data.body(self.sensor_body_id).xquat
        )
        agent_rotation = Rotation.from_quat(self.rotation)
        sensor_body_rot_rel_agent = agent_rotation.inv() * sensor_body_rot
        sensor_body_rot_quat = qt.quaternion(*sensor_body_rot_rel_agent.as_quat())

        sensor_states = {}
        for sensor_id, sensor_cfg in self._sensor_configs.items():
            # This code assumes that the position of the sensor body, or sensors
            # relative to the agent CANNOT change. This is because we use the
            # configured position of the sensor (rel. agent) to compute positions.
            # This constraint can be removed by computing the sensor's position
            # relative agent from their world coordinates.
            sensor_pos_rel_agent = sensor_body_rot_rel_agent.apply(sensor_cfg.position)
            sensor_states[sensor_id] = SensorState(
                position=cast("VectorXYZ", tuple(sensor_pos_rel_agent)),
                rotation=sensor_body_rot_quat,
            )
        return AgentState(
            position=self.position,
            rotation=qt.quaternion(*self.rotation),
            sensors=sensor_states,
        )

    def reset(self) -> None:
        self.position = self._initial_position
        self.rotation = self._initial_rotation
        self.set_sensor_rotation(IDENTITY_QUATERNION)

    def move_along_local_axis(self, distance: float, axis: Axis) -> None:
        """Move the embodiment along an axis relative to its local basis."""
        rotation = Rotation.from_quat(self.rotation)
        rotation_matrix = rotation.as_matrix()
        axis_vector = rotation_matrix[:, axis] * distance
        new_xyz = np.array(self.position) + axis_vector
        self.position = new_xyz

    def yaw(self, delta_theta: float) -> None:
        """Yaw the embodiment by delta_theta degrees."""
        delta_theta_rot = Rotation.from_euler("xyz", (0, delta_theta, 0), degrees=True)
        rotation = Rotation.from_quat(self.rotation)
        new_rotation = rotation * delta_theta_rot
        self.rotation = cast("QuaternionWXYZ", tuple(new_rotation.as_quat()))

    def pitch(self, delta_phi: float) -> None:
        """Pitch the embodiment by delta_phi degrees."""
        delta_phi_rot = Rotation.from_euler("xyz", (delta_phi, 0, 0), degrees=True)
        rotation = Rotation.from_quat(self.rotation)
        new_rotation = rotation * delta_phi_rot
        self.rotation = cast("QuaternionWXYZ", tuple(new_rotation.as_quat()))

    def pitch_sensor(self, delta_phi: float, constraint: float | None) -> None:
        """Pitch the sensor body by delta_phi degrees while remaining constrained.

        Note: this DOES NOT change the orientation of the embodiment.
        """
        if constraint is not None:
            # If the new pitch is outside the constrained range, we want to
            # calculate the maximum amount of movement we can do while staying
            # within the range.
            new_pitch = self._sensor_pitch + delta_phi

            if new_pitch > constraint:
                delta_phi = constraint - self._sensor_pitch
            elif new_pitch < -constraint:
                delta_phi = -constraint - self._sensor_pitch

        self._sensor_pitch += delta_phi

    def set_pose(self, location: VectorXYZ, rotation: QuaternionWXYZ) -> None:
        """Set the location and rotation of the embodiment to the provided values."""
        # TODO: replace with a property setter using a Pose object
        self.position = location
        self.rotation = rotation

    def set_sensor_rotation(self, rotation_quat: QuaternionWXYZ) -> None:
        """Sets the orientation of the sensor body, relative to the embodiment.

        Note: while this does take a full rotation quaternion, it DOES NOT change the
        orientation outside the x-axis of the sensor body, i.e. the body can only
        pitch up and down.
        """
        rotation = Rotation.from_quat(rotation_quat)
        angles = rotation.as_euler("xyz", degrees=False)
        qpos_addr = self.sim.model.jnt_qposadr[self.pitch_joint.id]
        self.sim.data.qpos[qpos_addr] = angles[0]


class NoopAgent(Agent):
    """A simple multi-sensor agent that doesn't respond to actions.

    It does not implement any of the actuate methods defined by the various
    Action Actuators. The simulator is designed to catch the errors for these
    missing methods and log that the agent doesn't understand them.

    It also cannot be used with a positioning procedure, since it can't move,
    and the procedure will make no forward progress.
    """

    def __init__(
        self,
        simulator: MuJoCoSimulator,
        agent_id: AgentID,
        sensor_configs: dict[SensorID, SensorConfig],
        position: VectorXYZ = ZERO_VECTOR,
        rotation: QuaternionWXYZ = IDENTITY_QUATERNION,
    ):
        self._embodiment = Embodiment(
            simulator, agent_id, sensor_configs, position, rotation
        )
        self.id = agent_id

    @property
    def state(self) -> AgentState:
        return self._embodiment.state

    @property
    def observations(self) -> AgentObservations:
        return self._embodiment.observations

    def reset(self) -> None:
        self._embodiment.reset()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(id={self.id})"


class DistantAgent(Agent):
    """A multi-sensor agent for sensing objects from a distance."""

    def __init__(
        self,
        simulator: MuJoCoSimulator,
        agent_id: AgentID,
        sensor_configs: dict[SensorID, SensorConfig],
        position: VectorXYZ = ZERO_VECTOR,
        rotation: QuaternionWXYZ = IDENTITY_QUATERNION,
    ):
        self._embodiment = Embodiment(
            simulator, agent_id, sensor_configs, position, rotation
        )
        self.id = agent_id

    @property
    def state(self) -> AgentState:
        return self._embodiment.state

    @property
    def observations(self) -> AgentObservations:
        return self._embodiment.observations

    def reset(self) -> None:
        self._embodiment.reset()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(id={self.id})"

    def actuate_set_agent_pose(self, action: SetAgentPose) -> None:
        """Directly sets the agent's position and location."""
        rotation = action.rotation_quat
        if isinstance(rotation, qt.quaternion):
            # TODO: Fix all the places SetAgentPose is created
            logger.warning(
                "SetAgentPose rotation is a qt.quaternion and not a QuaternionWXYZ."
            )
            rotation = cast("QuaternionWXYZ", tuple(qt.as_float_array(rotation)))
        self._embodiment.set_pose(action.location, rotation)

    def actuate_set_sensor_rotation(self, action: SetSensorRotation) -> None:
        """Directly sets the sensors' pitch (X-axis rotation)."""
        rotation = action.rotation_quat
        if isinstance(rotation, qt.quaternion):
            # TODO: Fix all the places SetSensorRotation is created
            logger.warning(
                "SetSensorRotation rotation is a qt.quaternion and "
                "not a QuaternionWXYZ."
            )
            rotation = cast("QuaternionWXYZ", tuple(qt.as_float_array(rotation)))
        self._embodiment.set_sensor_rotation(rotation)

    def actuate_move_forward(self, action: MoveForward) -> None:
        """Moves the agent along its Z axis.

        If a negative distance is supplied, the agent will instead move backwards
        along its Z axis.
        """
        # The "forward" direction is in the negative-Z direction, so we need to
        # negate the distance we've been given.
        self._embodiment.move_along_local_axis(-action.distance, axis=Axis.Z)

    def actuate_turn_right(self, action: TurnRight) -> None:
        """Rotates the agent around its Y axis to the right.

        If a negative angle is supplied, the agent will instead rotate to the left.
        """
        # Yaw degrees are positive in the anticlockwise direction and negative in the
        # clockwise direction, so we need to negate the degrees we were given.
        self._embodiment.yaw(-action.rotation_degrees)

    def actuate_turn_left(self, action: TurnLeft) -> None:
        """Rotates the agent around its Y axis to the left.

        If a negative angle is supplied, the agent will instead rotate to the right.
        """
        self._embodiment.yaw(action.rotation_degrees)

    def actuate_look_up(self, action: LookUp) -> None:
        """Pitches the sensors up around the sensors' X axis.

        This DOES NOT pitch the agent itself. A negative angle will result in the
        sensors being pitched down instead.
        """
        self._embodiment.pitch_sensor(
            action.rotation_degrees, action.constraint_degrees
        )

    def actuate_look_down(self, action: LookDown) -> None:
        """Pitches the sensors down around the sensors' X axis.

        This DOES NOT pitch the agent itself. A negative angle will result in the
        sensors being pitched up instead.
        """
        self._embodiment.pitch_sensor(
            -action.rotation_degrees, action.constraint_degrees
        )


class SurfaceAgent(Agent):
    """A multi-sensor agent for sensing objects with a surface sensor."""

    def __init__(
        self,
        simulator: MuJoCoSimulator,
        agent_id: AgentID,
        sensor_configs: dict[SensorID, SensorConfig],
        position: VectorXYZ = ZERO_VECTOR,
        rotation: QuaternionWXYZ = IDENTITY_QUATERNION,
        surface_sensor_id: SensorID = DEFAULT_SURFACE_SENSOR_ID,
        contact_range: float = 0.05,
        search_range: float = 1.0,
    ):
        """Initialize the agent.

        Args:
            simulator: The simulator the agent lives in.
            agent_id: The agent's ID.
            sensor_configs: The agent's sensors.
            position: Initial position.
            rotation: Initial rotation.
            surface_sensor_id: The sensor that `SettleOnSurface` keeps on the
                surface.
            contact_range: Beyond this distance the surface sensor is considered
                to be off the surface. Should not exceed the depth at which the
                sensor's observations are clipped.
            search_range: How far away `SettleOnSurface` looks for a lost surface.
        """
        self._embodiment = Embodiment(
            simulator, agent_id, sensor_configs, position, rotation
        )
        self.id = agent_id
        self._surface_sensor_config = sensor_configs.get(surface_sensor_id)
        self._surface_sensor_id = surface_sensor_id
        self._contact_range = contact_range
        self._search_range = search_range
        self._surface_reflex: RayCastSurfaceReflex | None = None

    @property
    def state(self) -> AgentState:
        return self._embodiment.state

    @property
    def observations(self) -> AgentObservations:
        return self._embodiment.observations

    def reset(self) -> None:
        self._embodiment.reset()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(id={self.id})"

    def actuate_move_forward(self, action: MoveForward) -> None:
        """Moves the agent along its Z axis.

        If a negative distance is supplied, the agent will instead move backwards
        towards the positive-Z direction.
        """
        # The "forward" direction is in the negative-Z direction, so we need to
        # negate the distance we've been given.
        self._embodiment.move_along_local_axis(-action.distance, axis=Axis.Z)

    def actuate_orient_horizontal(self, action: OrientHorizontal) -> None:
        """Reorients the agent in the horizontal direction.

        The result of an OrientHorizontal action is to try to orbit the agent around
        the object horizontally, using the distances and angle to determine where it
        ends up.

        The provided values are ASSUMED by this method to be calculated to orbit
        the agent around the target object.
        """
        self._embodiment.move_along_local_axis(-action.left_distance, axis=Axis.X)
        # OrientHorizontal represents the rotation using clockwise angles, and
        # we are using anticlockwise angles for yaw, so we need to negate the value.
        self._embodiment.yaw(-action.rotation_degrees)
        self._embodiment.move_along_local_axis(-action.forward_distance, axis=Axis.Z)

    def actuate_orient_vertical(self, action: OrientVertical) -> None:
        """Reorients the agent in the vertical direction.

        The result of an OrientVertical action is to try to orbit the agent around
        the object vertically, using the distances and angle to determine where it
        ends up.

        The provided values are ASSUMED by this method to be calculated to orbit
        the agent around the target object.
        """
        self._embodiment.move_along_local_axis(-action.down_distance, axis=Axis.Y)
        self._embodiment.pitch(action.rotation_degrees)
        self._embodiment.move_along_local_axis(-action.forward_distance, axis=Axis.Z)

    def actuate_move_tangentially(self, action: MoveTangentially) -> None:
        """Move the agent in a direction tangential to the direction it is facing.

        This method ASSUMES a few things about the direction in the received action.
        - The direction is a unit vector with a magnitude of 1.
        - The direction is in world coordinates. The surface policies already rotate
          their heading by the agent's rotation, so it is not rotated again here.
        - The direction is a vector tangential to the direction the agent is facing.

        If any of these assumptions is not true, this code will produce erroneous
        results.
        """
        if action.distance == 0.0:
            return
        direction = np.array(action.direction)

        self._embodiment.position = (
            np.array(self._embodiment.position) + direction * action.distance
        )

    def actuate_settle_on_surface(self, action: SettleOnSurface) -> None:
        """Slides along the surface, then seats the surface sensor on it.

        All of the movements needed to follow the surface, or to find it again,
        happen here. See `RayCastSurfaceReflex`.

        Raises:
            ValueError: If the agent does not have its surface sensor.
        """
        if self._surface_reflex is None:
            config = self._surface_sensor_config
            if config is None:
                raise ValueError(
                    f"{self} has no sensor '{self._surface_sensor_id}' to keep on "
                    "the surface"
                )
            half_fov_tan_y = np.tan(
                np.deg2rad(
                    zoom_fovy(DEFAULT_CAMERA_FOVH, config.resolution, config.zoom)
                )
                / 2.0
            )
            aspect = config.resolution.width / config.resolution.height
            self._surface_reflex = RayCastSurfaceReflex(
                embodiment=self._embodiment,
                sensor_offset=config.position,
                half_fov_tan=(half_fov_tan_y * aspect, half_fov_tan_y),
                contact_range=self._contact_range,
                search_range=self._search_range,
            )
        self._surface_reflex.settle(
            distance=action.distance,
            slide_distance=action.slide_distance,
            slide_direction=action.slide_direction,
        )

    def actuate_set_agent_pose(self, action: SetAgentPose) -> None:
        """Directly sets the agent's position and location."""
        rotation = action.rotation_quat
        if isinstance(rotation, qt.quaternion):
            # TODO: Fix all the places SetAgentPose is created
            logger.warning(
                "SetAgentPose rotation is a qt.quaternion and not a QuaternionWXYZ."
            )
            rotation = cast("QuaternionWXYZ", tuple(qt.as_float_array(rotation)))
        self._embodiment.set_pose(action.location, rotation)

    def actuate_set_sensor_rotation(self, action: SetSensorRotation) -> None:
        """Directly sets the sensors' pitch (X-axis rotation)."""
        rotation = action.rotation_quat
        if isinstance(rotation, qt.quaternion):
            # TODO: Fix all the places SetSensorRotation is created
            logger.warning(
                "SetSensorRotation rotation is a qt.quaternion and "
                "not a QuaternionWXYZ."
            )
            rotation = cast("QuaternionWXYZ", tuple(qt.as_float_array(rotation)))
        self._embodiment.set_sensor_rotation(rotation)
