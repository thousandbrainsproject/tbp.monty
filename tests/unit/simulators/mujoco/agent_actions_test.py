# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import partial
from typing import Any, ClassVar, Concatenate, ParamSpec, Self
from unittest import TestCase
from unittest.mock import MagicMock, patch, sentinel

import hypothesis.strategies as st
import numpy as np
import pytest
import quaternion as qt
from hypothesis import example, given, settings
from parameterized import parameterized_class

from tbp.monty.frameworks.actions.actions import (
    LookDown,
    LookUp,
    MoveForward,
    SetAgentPose,
    SetSensorRotation,
    SlideAlongSurface,
    TouchSurface,
    TurnLeft,
    TurnRight,
)
from tbp.monty.frameworks.agents import AgentID
from tbp.monty.frameworks.sensors import Resolution2D, SensorConfig, SensorID
from tbp.monty.geometry import Rotation
from tbp.monty.math import (
    DEFAULT_TOLERANCE,
    QuaternionWXYZ,
    VectorXYZ,
)
from tbp.monty.simulators.mujoco import MuJoCoSimulator
from tbp.monty.simulators.mujoco.agents import (
    DEFAULT_CAMERA_FOVH,
    DistantAgent,
    SurfaceAgent,
)
from tbp.monty.simulators.mujoco.simulator import (
    DEFAULT_RESOLUTION,
    ActuateMethodMissing,
)
from tests.strategies.geometry import position
from tests.unit.simulators.mujoco.strategies import (
    constrained_angle,
    unit_quaternion,
    x_rotation_quaterion,
)

AGENT_ID = AgentID("agent_id_0")
PATCH_SENSOR_ID = SensorID("sensor_id_0")

P = ParamSpec("P")

type ActionsTestMethod[**P] = Callable[Concatenate[ActionsTest, P], None]


def sim_reset[**P](fn: ActionsTestMethod[P]) -> ActionsTestMethod[P]:
    """A test decorator that resets the simulator on exit.

    Needed because Hypothesis runs all the test cases for a @given test in one run
    without calling TestCase.setUp and TestCase.tearDown in between.

    Returns:
        decorated actuate test method
    """

    def wrapper(self: ActionsTest, /, *args: P.args, **kwargs: P.kwargs) -> None:
        try:
            return fn(self, *args, **kwargs)
        finally:
            self.sim.reset()

    return wrapper


@contextmanager
def skip_on_missing_actuate() -> Generator[None]:
    """A test decorator that skips tests for missing actuate methods.

    Not all agents implement all actuate methods, so we skip the tests that
    cover those methods.
    """
    try:
        yield
    except ActuateMethodMissing as e:
        pytest.skip(
            reason=f"{e.agent_class.__name__} missing {e.method_name} method "
            f"under test."
        )


def agent_test_name(
    cls: type,
    num: int,  # noqa: ARG001
    params_dict: dict[str, Any],
) -> str:
    """Function used by `parameterized_class` to determine the class name for the test.

    By default, the test classes that `parameterized_class` generates are just the class
    name with a number at the end. This makes it hard to know which agent class under
    test had the failure.

    Returns:
        The base test case class name with the agent class name prepended.
    """
    agent_name = params_dict["agent_class"].__name__
    return f"{agent_name}{cls.__name__}"


@parameterized_class(
    [
        {"agent_class": DistantAgent, "agent_arguments": {}},
        {
            "agent_class": SurfaceAgent,
            "agent_arguments": {"surface_sensor_id": PATCH_SENSOR_ID},
        },
    ],
    class_name_func=agent_test_name,
)
class ActionsTest(TestCase):
    """This tests the actuate methods on the agents.

    Rather than duplicate the test code for each agent, we run this suite over
    the agent classes.
    """

    sim: ClassVar[MuJoCoSimulator]
    agent_class: ClassVar[type]
    agent_arguments: ClassVar[dict[str, Any]]

    @classmethod
    def setUpClass(cls) -> None:
        # Use a single shared simulator since Hypothesis will rerun the
        # tests multiple times, and this cuts down on the runtime, but
        # leads to other complications, see `sim_reset` above.
        cls.sim = MuJoCoSimulator(
            agents=[
                partial(
                    cls.agent_class,
                    agent_id=AGENT_ID,
                    sensor_configs={
                        PATCH_SENSOR_ID: SensorConfig(
                            resolution=DEFAULT_RESOLUTION,
                        ),
                    },
                    **cls.agent_arguments,
                )
            ]
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.sim.close()

    def tearDown(self) -> None:
        self.sim.reset()

    @given(
        final_position=position(),
        final_rotation=unit_quaternion(),
    )
    @settings(deadline=None)
    @skip_on_missing_actuate()
    @sim_reset
    def test_set_agent_pose(
        self: Self, /, final_position: VectorXYZ, final_rotation: QuaternionWXYZ
    ) -> None:
        action = SetAgentPose(
            agent_id=AGENT_ID,
            location=final_position,
            rotation_quat=final_rotation,
        )
        self.sim.step([action])

        agent_state = self.sim.states[AGENT_ID]
        assert agent_state.position == final_position
        assert agent_state.rotation == qt.quaternion(*final_rotation)

    @given(
        sensor_rotation=x_rotation_quaterion(),
    )
    # Example of a quaternion that is rotated to its negative, which is an
    # equivalent rotation.
    @example(sensor_rotation=(-0.4161468365471424, 0.9092974268256817, 0.0, 0.0))
    @settings(deadline=None)
    @skip_on_missing_actuate()
    @sim_reset
    def test_set_sensor_rotation(
        self: Self, /, sensor_rotation: QuaternionWXYZ
    ) -> None:
        action = SetSensorRotation(agent_id=AGENT_ID, rotation_quat=sensor_rotation)
        self.sim.step([action])

        sensor_state = self.sim.states[AGENT_ID].sensors[PATCH_SENSOR_ID]
        assert sensor_state.position == (0.0, 0.0, 0.0)
        # Due to the transformations that happen to sensor.rotation, some of the
        # quaternions are rotated to their negative, which represents the same rotation.
        # Changing to Rotation side-steps that issue when testing the results.
        sensor_rot = Rotation.from_quat(qt.as_float_array(sensor_state.rotation))
        expected_rot = Rotation.from_quat(sensor_rotation)
        assert expected_rot.approx_equal(sensor_rot)

    @given(distance=st.floats(min_value=0.0, max_value=10.0))
    @settings(deadline=None)
    @skip_on_missing_actuate()
    @sim_reset
    def test_move_forward(self: Self, /, distance: float) -> None:
        action = MoveForward(agent_id=AGENT_ID, distance=distance)

        self.sim.step([action])

        agent_state = self.sim.states[AGENT_ID]
        # Moving forward moves the agent in the negative Z direction, so the
        # moved distance will be the negative of the requested distance.
        assert agent_state.position == (0.0, 0.0, -distance)

    @given(delta_theta=st.floats(min_value=-180.0, max_value=180.0))
    @settings(deadline=None)
    @skip_on_missing_actuate()
    @sim_reset
    def test_turn_right(self: Self, /, delta_theta: float) -> None:
        action = TurnRight(agent_id=AGENT_ID, rotation_degrees=delta_theta)

        self.sim.step([action])

        agent_state = self.sim.states[AGENT_ID]
        agent_rot = Rotation.from_quat(qt.as_float_array(agent_state.rotation))
        expected_rot = Rotation.from_euler(
            "xyz", [0.0, -delta_theta, 0.0], degrees=True
        )

        assert agent_rot.approx_equal(expected_rot)

    @given(delta_theta=st.floats(min_value=-180.0, max_value=180.0))
    @settings(deadline=None)
    @skip_on_missing_actuate()
    @sim_reset
    def test_turn_left(self: Self, /, delta_theta: float) -> None:
        action = TurnLeft(agent_id=AGENT_ID, rotation_degrees=delta_theta)

        self.sim.step([action])

        agent_state = self.sim.states[AGENT_ID]
        agent_rot = Rotation.from_quat(qt.as_float_array(agent_state.rotation))
        expected_rot = Rotation.from_euler("xyz", [0.0, delta_theta, 0.0], degrees=True)

        assert agent_rot.approx_equal(expected_rot)

    @given(angles=constrained_angle())
    @settings(deadline=None)
    @skip_on_missing_actuate()
    @sim_reset
    def test_look_up(self: Self, /, angles: tuple[float, float]) -> None:
        """Test LookUp actions with angles less than constraint move by that angle."""
        angle, constraint = angles
        action = LookUp(
            agent_id=AGENT_ID,
            rotation_degrees=angle,
            constraint_degrees=constraint,
        )
        expected_rot = Rotation.from_euler("xyz", [angle, 0.0, 0.0], degrees=True)

        self.sim.step([action])
        sensor_state = self.sim.states[AGENT_ID].sensors[PATCH_SENSOR_ID]
        sensor_rot = Rotation.from_quat(qt.as_float_array(sensor_state.rotation))

        assert sensor_rot.approx_equal(expected_rot)

    @given(
        delta_phi1=st.floats(min_value=-180.0, max_value=180.0),
        delta_phi2=st.floats(min_value=-180.0, max_value=180.0),
        phi_limit=st.floats(min_value=0.0, max_value=180.0),
    )
    @settings(deadline=None)
    @skip_on_missing_actuate()
    @sim_reset
    def test_multiple_look_up_constrained(
        self: Self, /, delta_phi1: float, delta_phi2: float, phi_limit: float
    ) -> None:
        """Test that multiple LookUp actions are properly constrained."""
        actions = [
            LookUp(
                agent_id=AGENT_ID,
                rotation_degrees=delta_phi1,
                constraint_degrees=phi_limit,
            ),
            LookUp(
                agent_id=AGENT_ID,
                rotation_degrees=delta_phi2,
                constraint_degrees=phi_limit,
            ),
        ]

        self.sim.step(actions)
        sensor_state = self.sim.states[AGENT_ID].sensors[PATCH_SENSOR_ID]
        sensor_rot = Rotation.from_quat(qt.as_float_array(sensor_state.rotation))

        pitch, _, _ = sensor_rot.as_euler("xyz", degrees=True)
        assert abs(pitch) <= phi_limit + DEFAULT_TOLERANCE

    @given(angles=constrained_angle())
    @settings(deadline=None)
    @skip_on_missing_actuate()
    @sim_reset
    def test_look_down(self: Self, /, angles: tuple[float, float]) -> None:
        """Test LookDown actions with angles less than constraint move by that angle."""
        angle, constraint = angles
        action = LookDown(
            agent_id=AGENT_ID,
            rotation_degrees=angle,
            constraint_degrees=constraint,
        )
        expected_rot = Rotation.from_euler("xyz", [-angle, 0.0, 0.0], degrees=True)

        self.sim.step([action])
        sensor_state = self.sim.states[AGENT_ID].sensors[PATCH_SENSOR_ID]
        sensor_rot = Rotation.from_quat(qt.as_float_array(sensor_state.rotation))

        assert sensor_rot.approx_equal(expected_rot)

    @given(
        delta_phi1=st.floats(min_value=-180.0, max_value=180.0),
        delta_phi2=st.floats(min_value=-180.0, max_value=180.0),
        phi_limit=st.floats(min_value=0.0, max_value=180.0),
    )
    @settings(deadline=None)
    @skip_on_missing_actuate()
    @sim_reset
    def test_multiple_look_down_constrained(
        self: Self, /, delta_phi1: float, delta_phi2: float, phi_limit: float
    ) -> None:
        """Test that multiple LookDown actions are properly constrained."""
        actions = [
            LookDown(
                agent_id=AGENT_ID,
                rotation_degrees=delta_phi1,
                constraint_degrees=phi_limit,
            ),
            LookDown(
                agent_id=AGENT_ID,
                rotation_degrees=delta_phi2,
                constraint_degrees=phi_limit,
            ),
        ]

        self.sim.step(actions)
        sensor_state = self.sim.states[AGENT_ID].sensors[PATCH_SENSOR_ID]
        sensor_rot = Rotation.from_quat(qt.as_float_array(sensor_state.rotation))

        pitch, _, _ = sensor_rot.as_euler("xyz", degrees=True)
        assert abs(pitch) <= phi_limit + DEFAULT_TOLERANCE


MAX_RESOLUTION = 256
"""Bounds the width and height of the surface sensor's resolution, in pixels."""

MAX_ZOOM = 20.0

resolutions = st.builds(
    Resolution2D,
    width=st.integers(min_value=1, max_value=MAX_RESOLUTION),
    height=st.integers(min_value=1, max_value=MAX_RESOLUTION),
)
zooms = st.floats(min_value=1.0, max_value=MAX_ZOOM)


OTHER_SENSOR_IDS = [SensorID("sensor_id_1"), SensorID("sensor_id_2")]
"""Sensors of a surface agent other than the one it puts on the surface."""

other_sensor_ids = st.sets(st.sampled_from(OTHER_SENSOR_IDS))


class InitTest(TestCase):
    @patch("tbp.monty.simulators.mujoco.agents.SurfaceFinder")
    def test_calls_surface_finder_with_surface_sensor_position(
        self, finder_class_mock: MagicMock
    ) -> None:
        agent = SurfaceAgent(
            simulator=MagicMock(),
            agent_id=AGENT_ID,
            sensor_configs={
                OTHER_SENSOR_IDS[0]: SensorConfig(
                    resolution=DEFAULT_RESOLUTION, position=sentinel.other_position
                ),
                PATCH_SENSOR_ID: SensorConfig(
                    resolution=DEFAULT_RESOLUTION, position=sentinel.position
                ),
            },
            surface_sensor_id=PATCH_SENSOR_ID,
        )

        finder_class_mock.assert_called_once()
        finder_arguments = finder_class_mock.call_args.kwargs
        assert finder_arguments["embodiment"] is agent._embodiment
        assert finder_arguments["sensor_offset"] is sentinel.position

    @given(resolution=resolutions, zoom=zooms)
    @patch("tbp.monty.simulators.mujoco.agents.SurfaceFinder")
    def test_calls_surface_finder_with_surface_sensor_field_of_view(
        self,
        finder_class_mock: MagicMock,
        resolution: Resolution2D,
        zoom: float,
    ) -> None:
        """Zooming in divides the tangent of half the field of view by the zoom."""
        half_fov_tan_horizontal = np.tan(np.deg2rad(DEFAULT_CAMERA_FOVH) / 2) / zoom
        half_fov_tan_vertical = (
            half_fov_tan_horizontal * resolution.height / resolution.width
        )

        SurfaceAgent(
            simulator=MagicMock(),
            agent_id=AGENT_ID,
            sensor_configs={
                PATCH_SENSOR_ID: SensorConfig(resolution=resolution, zoom=zoom)
            },
            surface_sensor_id=PATCH_SENSOR_ID,
        )

        np.testing.assert_allclose(
            finder_class_mock.call_args.kwargs["half_fov_tan"],
            (half_fov_tan_horizontal, half_fov_tan_vertical),
        )

    @given(sensor_ids=other_sensor_ids)
    def test_raises_value_error_given_sensor_configs_without_surface_sensor(
        self, sensor_ids: set[SensorID]
    ) -> None:
        sensor_configs = {
            sensor_id: SensorConfig(resolution=DEFAULT_RESOLUTION)
            for sensor_id in sensor_ids
        }

        with pytest.raises(ValueError, match="no sensor"):
            SurfaceAgent(
                simulator=MagicMock(),
                agent_id=AGENT_ID,
                sensor_configs=sensor_configs,
                surface_sensor_id=PATCH_SENSOR_ID,
            )


class ActuateTouchSurfaceTest(TestCase):
    @patch("tbp.monty.simulators.mujoco.agents.SurfaceFinder")
    def test_calls_touch_surface(self, finder_class_mock: MagicMock) -> None:
        agent = SurfaceAgent(
            simulator=MagicMock(),
            agent_id=AGENT_ID,
            sensor_configs={
                PATCH_SENSOR_ID: SensorConfig(resolution=DEFAULT_RESOLUTION)
            },
            surface_sensor_id=PATCH_SENSOR_ID,
        )
        action = TouchSurface(
            agent_id=AGENT_ID, standoff_distance=sentinel.standoff_distance
        )

        agent.actuate_touch_surface(action)

        finder_class_mock.return_value.touch_surface.assert_called_once_with(
            sentinel.standoff_distance
        )

    def test_seats_surface_sensor_on_object_in_simulator(self) -> None:
        """The agent starts at the origin looking down the -Z axis at a sphere."""
        radius = 0.1
        distance = 0.025
        simulator = MuJoCoSimulator(
            agents=[
                partial(
                    SurfaceAgent,
                    agent_id=AGENT_ID,
                    sensor_configs={
                        PATCH_SENSOR_ID: SensorConfig(
                            resolution=DEFAULT_RESOLUTION, zoom=10.0
                        )
                    },
                    surface_sensor_id=PATCH_SENSOR_ID,
                )
            ]
        )
        self.addCleanup(simulator.close)
        simulator.add_object(
            "sphere", position=(0.0, 0.0, -0.5), scale=(radius, radius, radius)
        )

        simulator.step([TouchSurface(agent_id=AGENT_ID, standoff_distance=distance)])

        np.testing.assert_allclose(
            simulator.states[AGENT_ID].position,
            (0.0, 0.0, -0.5 + radius + distance),
            atol=DEFAULT_TOLERANCE,
        )


MAX_SLIDE_DISTANCE = 0.1

slide_distances = st.floats(min_value=-MAX_SLIDE_DISTANCE, max_value=MAX_SLIDE_DISTANCE)


class ActuateSlideAlongSurfaceTest(TestCase):
    @given(start=position(), distance=slide_distances, direction=position())
    @patch("tbp.monty.simulators.mujoco.agents.SurfaceFinder")
    @patch("tbp.monty.simulators.mujoco.agents.Embodiment")
    def test_calls_touch_surface_after_moving_agent(
        self,
        embodiment_class_mock: MagicMock,
        finder_class_mock: MagicMock,
        start: VectorXYZ,
        distance: float,
        direction: VectorXYZ,
    ) -> None:
        agent = SurfaceAgent(
            simulator=MagicMock(),
            agent_id=AGENT_ID,
            sensor_configs={
                PATCH_SENSOR_ID: SensorConfig(resolution=DEFAULT_RESOLUTION)
            },
            surface_sensor_id=PATCH_SENSOR_ID,
        )
        embodiment_mock = embodiment_class_mock.return_value
        embodiment_mock.position = start
        touch_surface_mock = finder_class_mock.return_value.touch_surface
        positions_touched_from = []
        touch_surface_mock.side_effect = lambda _: positions_touched_from.append(
            embodiment_mock.position
        )
        action = SlideAlongSurface(
            agent_id=AGENT_ID,
            distance=distance,
            direction=direction,
            standoff_distance=sentinel.standoff_distance,
        )

        agent.actuate_slide_along_surface(action)

        touch_surface_mock.assert_called_once_with(sentinel.standoff_distance)
        np.testing.assert_allclose(
            positions_touched_from,
            [np.array(start) + distance * np.array(direction)],
        )

    def test_moves_surface_sensor_along_object_in_simulator(self) -> None:
        """The agent starts at the origin, seated on a face of a cube below -Z."""
        half_size = 0.5
        standoff_distance = 0.025
        slide_distance = 0.1
        simulator = MuJoCoSimulator(
            agents=[
                partial(
                    SurfaceAgent,
                    agent_id=AGENT_ID,
                    sensor_configs={
                        PATCH_SENSOR_ID: SensorConfig(
                            resolution=DEFAULT_RESOLUTION, zoom=10.0
                        )
                    },
                    surface_sensor_id=PATCH_SENSOR_ID,
                )
            ]
        )
        self.addCleanup(simulator.close)
        simulator.add_object(
            "box",
            position=(0.0, 0.0, -(standoff_distance + half_size)),
            scale=(half_size, half_size, half_size),
        )

        simulator.step(
            [
                SlideAlongSurface(
                    agent_id=AGENT_ID,
                    distance=slide_distance,
                    direction=(1.0, 0.0, 0.0),
                    standoff_distance=standoff_distance,
                )
            ]
        )

        np.testing.assert_allclose(
            simulator.states[AGENT_ID].position,
            (slide_distance, 0.0, 0.0),
            atol=DEFAULT_TOLERANCE,
        )
