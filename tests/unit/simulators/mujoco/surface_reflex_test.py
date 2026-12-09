# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

import unittest
from dataclasses import dataclass
from functools import partial
from typing import cast
from unittest.mock import MagicMock, patch, sentinel

import mujoco
import numpy as np
import numpy.testing as nptest
import numpy.typing as npt
from hypothesis import given, settings
from hypothesis import strategies as st

from tbp.monty.frameworks.agents import AgentID
from tbp.monty.geometry import Rotation
from tbp.monty.math import ZERO_VECTOR, QuaternionWXYZ, VectorXYZ
from tbp.monty.simulators.mujoco import MuJoCoSimulator
from tbp.monty.simulators.mujoco.agents import Embodiment, SurfaceAgent
from tbp.monty.simulators.mujoco.surface_reflex import (
    RayCastSurfaceReflex,
    fibonacci_sphere,
)
from tests.unit.simulators.mujoco.strategies import unit_quaternion

AGENT_ID = AgentID("agent_id_0")

HALF_FOV_TAN = (0.1, 0.1)
"""Half fields of view of the reflex under test: those of a patch at zoom 10."""

CONTACT_RANGE = 0.05
"""The reflex's `contact_range` in the tests that pin how far it reaches."""

SEARCH_RANGE = 0.5
"""The reflex's `search_range` in the tests that pin how far it searches."""

MIN_DISTANCE = 0.01
MAX_DISTANCE = 0.05
"""Bounds on the distance the reflex is asked to hold from the surface."""

MIN_SPHERE_RADIUS = 0.025
"""Keeps a sphere `SEARCH_RANGE` away wider than the gaps between search rays."""
MAX_SPHERE_RADIUS = 0.1

MAX_SENSOR_OFFSET = 0.03
"""Bounds each coordinate of the sensor's position relative to the agent."""

CUBE_HALF_SIZE = 0.5
"""Half the side of the cubes that the flat surfaces in these tests are faces of."""

POSITION_TOLERANCE = 1e-6
DIRECTION_TOLERANCE = 1e-3
"""Allowed error in each coordinate of a unit vector, about 0.06 degrees."""

distances = st.floats(min_value=MIN_DISTANCE, max_value=MAX_DISTANCE)
sphere_radii = st.floats(min_value=MIN_SPHERE_RADIUS, max_value=MAX_SPHERE_RADIUS)
angles = st.floats(min_value=0.0, max_value=2 * np.pi)
sensor_offsets = st.tuples(
    st.floats(min_value=-MAX_SENSOR_OFFSET, max_value=MAX_SENSOR_OFFSET),
    st.floats(min_value=-MAX_SENSOR_OFFSET, max_value=MAX_SENSOR_OFFSET),
    st.floats(min_value=-MAX_SENSOR_OFFSET, max_value=MAX_SENSOR_OFFSET),
)


@st.composite
def unit_vectors(draw: st.DrawFn) -> npt.NDArray[np.float64]:
    polar = draw(st.floats(min_value=0.0, max_value=np.pi))
    azimuth = draw(angles)
    return np.array(
        [
            np.sin(polar) * np.cos(azimuth),
            np.sin(polar) * np.sin(azimuth),
            np.cos(polar),
        ]
    )


def sensor_position(
    embodiment: Embodiment, sensor_offset: VectorXYZ = ZERO_VECTOR
) -> npt.NDArray[np.float64]:
    rotation = Rotation.from_quat(embodiment.rotation).as_matrix()
    return np.array(embodiment.position) + rotation @ np.array(sensor_offset)


def forward_axis(embodiment: Embodiment) -> npt.NDArray[np.float64]:
    """The direction the agent's sensors look in.

    Returns:
        The agent's -Z axis in world coordinates.
    """
    return -Rotation.from_quat(embodiment.rotation).as_matrix()[:, 2]


def surface_distance_ahead(simulator: MuJoCoSimulator, embodiment: Embodiment) -> float:
    """Measure, independently of the reflex, how far the surface ahead is.

    Returns:
        Distance from the agent to the first surface along its forward axis, or
        -1 if there is none.
    """
    return mujoco.mj_ray(
        simulator.model,
        simulator.data,
        np.array(embodiment.position),
        forward_axis(embodiment),
        None,
        1,
        -1,
        np.zeros(1, dtype=np.int32),
        None,
    )


MIN_DIRECTIONS = 2
"""One direction cannot be spread over the sphere."""
MAX_DIRECTIONS = 2000

direction_counts = st.integers(min_value=MIN_DIRECTIONS, max_value=MAX_DIRECTIONS)


class FibonacciSphereTest(unittest.TestCase):
    @given(n=direction_counts)
    def test_returns_n_unit_vectors(self, n: int) -> None:
        directions = fibonacci_sphere(n)

        self.assertEqual(directions.shape, (n, 3))
        nptest.assert_allclose(np.linalg.norm(directions, axis=1), np.ones(n))

    @given(n=direction_counts, direction=unit_vectors())
    def test_returns_vector_near_any_direction(
        self,
        n: int,
        direction: npt.NDArray[np.float64],
    ) -> None:
        """Evenly spread vectors leave no gap wider than their spacing."""
        spacing = np.sqrt(4 * np.pi / n)

        directions = fibonacci_sphere(n)

        self.assertGreaterEqual((directions @ direction).max(), np.cos(spacing))


@dataclass
class SphereScene:
    """A sphere at the origin and an agent somewhere near it.

    `sensor_gap` is how far the agent's sensor starts from the sphere's surface.
    """

    radius: float
    agent_position: VectorXYZ
    agent_rotation: QuaternionWXYZ
    sensor_offset: VectorXYZ
    sensor_gap: float


@st.composite
def sphere_scenes(
    draw: st.DrawFn,
    sensor_gaps: st.SearchStrategy[float],
    inside: bool = False,
) -> SphereScene:
    """Generate a sphere and a randomly posed agent.

    Strategy overview
    1. Draw the sphere, and where the sensor is: the direction from the sphere's
       centre, and the gap between the sensor and the sphere's surface (measured
       inwards if the sensor is `inside` the sphere).
    2. Draw the agent's rotation and the sensor's offset from the agent, and
       place the agent so that its sensor is where step 1 put it.

    Returns:
        The scene.
    """
    # 1.
    radius = draw(sphere_radii)
    direction = draw(unit_vectors())
    sensor_gap = draw(sensor_gaps)
    center_distance = radius - sensor_gap if inside else radius + sensor_gap
    sensor = direction * center_distance

    # 2.
    agent_rotation = draw(unit_quaternion())
    sensor_offset = draw(sensor_offsets)
    rotation = Rotation.from_quat(agent_rotation).as_matrix()
    agent_position = sensor - rotation @ np.array(sensor_offset)

    return SphereScene(
        radius=radius,
        agent_position=cast("VectorXYZ", tuple(agent_position)),
        agent_rotation=agent_rotation,
        sensor_offset=sensor_offset,
        sensor_gap=sensor_gap,
    )


sensor_gaps_within_search_range = st.floats(
    min_value=0.001, max_value=0.8 * SEARCH_RANGE
)
"""Stops short of `SEARCH_RANGE`: only the ray aimed at the sphere's centre is as
short as the gap, and the search rays are a few degrees apart."""

sensor_gaps_beyond_search_range = st.floats(
    min_value=1.1 * SEARCH_RANGE, max_value=2 * SEARCH_RANGE
)

sensor_gaps_inside_sphere = st.floats(min_value=0.001, max_value=MIN_SPHERE_RADIUS)
"""Depths below the surface, down to the centre of the smallest sphere."""

distances_reaching_contact_range = st.floats(
    min_value=MIN_DISTANCE, max_value=CONTACT_RANGE / 2
)
distances_reaching_past_contact_range = st.floats(
    min_value=CONTACT_RANGE / 2, max_value=2 * CONTACT_RANGE
)

slide_distances = st.floats(min_value=-0.1, max_value=0.1)
"""Signed; far smaller than `CUBE_HALF_SIZE`, so a slide stays on the cube's face."""

obstacle_gaps = st.floats(min_value=0.01, max_value=0.1)
"""How far the sensor has to travel before it is `distance` from an obstacle."""

slide_margins = st.floats(min_value=0.001, max_value=0.05)
"""By how much a slide overshoots, or falls short of, an obstacle or an edge."""

slide_signs = st.sampled_from([1.0, -1.0])
"""Sign of the slide distance; the slide direction is flipped to match."""


class SettleTest(unittest.TestCase):
    @patch("tbp.monty.simulators.mujoco.surface_reflex.RayCastSurfaceReflex._search")
    @patch("tbp.monty.simulators.mujoco.surface_reflex.RayCastSurfaceReflex._seat")
    @patch("tbp.monty.simulators.mujoco.surface_reflex.RayCastSurfaceReflex._slide")
    def test_calls_slide(
        self,
        slide_mock: MagicMock,
        seat_mock: MagicMock,  # noqa: ARG002
        search_mock: MagicMock,  # noqa: ARG002
    ) -> None:
        reflex = RayCastSurfaceReflex(
            embodiment=MagicMock(),
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
        )
        slide_direction_sentinel = (0.0, 1.0, 0.0)

        reflex.settle(
            MIN_DISTANCE,
            slide_distance=MAX_DISTANCE,
            slide_direction=slide_direction_sentinel,
        )

        slide_mock.assert_called_once()
        nptest.assert_array_equal(
            slide_mock.call_args.args[0], slide_direction_sentinel
        )
        self.assertEqual(slide_mock.call_args.args[1:], (MAX_DISTANCE, MIN_DISTANCE))

    @patch("tbp.monty.simulators.mujoco.surface_reflex.RayCastSurfaceReflex._search")
    @patch("tbp.monty.simulators.mujoco.surface_reflex.RayCastSurfaceReflex._seat")
    @patch("tbp.monty.simulators.mujoco.surface_reflex.RayCastSurfaceReflex._slide")
    def test_does_not_call_slide_given_no_slide_distance(
        self,
        slide_mock: MagicMock,
        seat_mock: MagicMock,  # noqa: ARG002
        search_mock: MagicMock,  # noqa: ARG002
    ) -> None:
        reflex = RayCastSurfaceReflex(
            embodiment=MagicMock(),
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
        )

        reflex.settle(MIN_DISTANCE)

        slide_mock.assert_not_called()

    @given(distance=distances_reaching_contact_range)
    @patch("tbp.monty.simulators.mujoco.surface_reflex.RayCastSurfaceReflex._search")
    @patch("tbp.monty.simulators.mujoco.surface_reflex.RayCastSurfaceReflex._seat")
    def test_calls_seat_reaching_as_far_as_contact_range(
        self,
        seat_mock: MagicMock,
        search_mock: MagicMock,  # noqa: ARG002
        distance: float,
    ) -> None:
        reflex = RayCastSurfaceReflex(
            embodiment=MagicMock(),
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
            contact_range=CONTACT_RANGE,
        )

        reflex.settle(distance)

        seat_mock.assert_called_once_with(distance, CONTACT_RANGE)

    @given(distance=distances_reaching_past_contact_range)
    @patch("tbp.monty.simulators.mujoco.surface_reflex.RayCastSurfaceReflex._search")
    @patch("tbp.monty.simulators.mujoco.surface_reflex.RayCastSurfaceReflex._seat")
    def test_calls_seat_reaching_as_far_as_twice_the_distance(
        self,
        seat_mock: MagicMock,
        search_mock: MagicMock,  # noqa: ARG002
        distance: float,
    ) -> None:
        reflex = RayCastSurfaceReflex(
            embodiment=MagicMock(),
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
            contact_range=CONTACT_RANGE,
        )

        reflex.settle(distance)

        seat_mock.assert_called_once_with(distance, 2 * distance)

    @patch("tbp.monty.simulators.mujoco.surface_reflex.RayCastSurfaceReflex._search")
    @patch("tbp.monty.simulators.mujoco.surface_reflex.RayCastSurfaceReflex._seat")
    def test_calls_search(
        self,
        seat_mock: MagicMock,
        search_mock: MagicMock,
    ) -> None:
        reflex = RayCastSurfaceReflex(
            embodiment=MagicMock(),
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
            contact_range=CONTACT_RANGE,
        )
        seat_mock.return_value = False

        reflex.settle(CONTACT_RANGE)

        search_mock.assert_called_once_with(CONTACT_RANGE, 2 * CONTACT_RANGE)

    @patch("tbp.monty.simulators.mujoco.surface_reflex.RayCastSurfaceReflex._search")
    @patch("tbp.monty.simulators.mujoco.surface_reflex.RayCastSurfaceReflex._seat")
    def test_returns_search_result_given_sensor_not_seated(
        self,
        seat_mock: MagicMock,
        search_mock: MagicMock,
    ) -> None:
        reflex = RayCastSurfaceReflex(
            embodiment=MagicMock(),
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
        )
        seat_mock.return_value = False
        search_mock.return_value = sentinel.found

        found = reflex.settle(MIN_DISTANCE)

        self.assertIs(found, sentinel.found)

    @given(
        scene=st.one_of(
            # The sensor starts outside the sphere, looking anywhere.
            sphere_scenes(sensor_gaps=sensor_gaps_within_search_range),
            # The sensor starts inside the sphere.
            sphere_scenes(sensor_gaps=sensor_gaps_inside_sphere, inside=True),
        ),
        distance=distances,
    )
    @settings(deadline=None)
    def test_seats_sensor_at_distance_from_sphere_facing_its_center(
        self,
        scene: SphereScene,
        distance: float,
    ) -> None:
        simulator = MuJoCoSimulator(
            agents=[
                partial(
                    SurfaceAgent,
                    agent_id=AGENT_ID,
                    sensor_configs={},
                    position=scene.agent_position,
                    rotation=scene.agent_rotation,
                )
            ]
        )
        simulator.add_object("sphere", scale=(scene.radius,) * 3)
        embodiment = cast("SurfaceAgent", simulator._agents[AGENT_ID])._embodiment
        reflex = RayCastSurfaceReflex(
            embodiment=embodiment,
            sensor_offset=scene.sensor_offset,
            half_fov_tan=HALF_FOV_TAN,
            search_range=SEARCH_RANGE,
        )

        found = reflex.settle(distance)

        sensor = sensor_position(embodiment, scene.sensor_offset)
        self.assertTrue(found)
        nptest.assert_allclose(
            np.linalg.norm(sensor), scene.radius + distance, atol=POSITION_TOLERANCE
        )
        nptest.assert_allclose(
            forward_axis(embodiment),
            -sensor / np.linalg.norm(sensor),
            atol=DIRECTION_TOLERANCE,
        )

    @given(
        scene=sphere_scenes(sensor_gaps=sensor_gaps_beyond_search_range),
        distance=distances,
    )
    @settings(deadline=None)
    def test_returns_false_and_stays_put_given_no_surface_in_search_range(
        self,
        scene: SphereScene,
        distance: float,
    ) -> None:
        simulator = MuJoCoSimulator(
            agents=[
                partial(
                    SurfaceAgent,
                    agent_id=AGENT_ID,
                    sensor_configs={},
                    position=scene.agent_position,
                    rotation=scene.agent_rotation,
                )
            ]
        )
        simulator.add_object("sphere", scale=(scene.radius,) * 3)
        embodiment = cast("SurfaceAgent", simulator._agents[AGENT_ID])._embodiment
        reflex = RayCastSurfaceReflex(
            embodiment=embodiment,
            sensor_offset=scene.sensor_offset,
            half_fov_tan=HALF_FOV_TAN,
            search_range=SEARCH_RANGE,
        )

        found = reflex.settle(distance)

        self.assertFalse(found)
        nptest.assert_allclose(
            embodiment.position, scene.agent_position, atol=POSITION_TOLERANCE
        )
        nptest.assert_allclose(
            Rotation.from_quat(embodiment.rotation).as_matrix(),
            Rotation.from_quat(scene.agent_rotation).as_matrix(),
            atol=DIRECTION_TOLERANCE,
        )

    @given(
        ahead_gap=st.floats(min_value=0.6 * SEARCH_RANGE, max_value=0.8 * SEARCH_RANGE),
        side_gap=st.floats(min_value=0.3 * SEARCH_RANGE, max_value=0.5 * SEARCH_RANGE),
        distance=distances,
    )
    @settings(deadline=None)
    def test_seats_sensor_on_surface_straight_ahead_given_nearer_surface_to_the_side(
        self,
        ahead_gap: float,
        side_gap: float,
        distance: float,
    ) -> None:
        simulator = MuJoCoSimulator(
            agents=[partial(SurfaceAgent, agent_id=AGENT_ID, sensor_configs={})]
        )
        # The agent starts at the origin, looking down the -Z axis.
        simulator.add_object(
            "sphere",
            position=(0.0, 0.0, -(ahead_gap + MIN_SPHERE_RADIUS)),
            scale=(MIN_SPHERE_RADIUS,) * 3,
        )
        simulator.add_object(
            "sphere",
            position=(side_gap + MIN_SPHERE_RADIUS, 0.0, 0.0),
            scale=(MIN_SPHERE_RADIUS,) * 3,
        )
        embodiment = cast("SurfaceAgent", simulator._agents[AGENT_ID])._embodiment
        reflex = RayCastSurfaceReflex(
            embodiment=embodiment,
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
            search_range=SEARCH_RANGE,
        )

        reflex.settle(distance)

        nptest.assert_allclose(
            embodiment.position,
            (0.0, 0.0, -(ahead_gap - distance)),
            atol=POSITION_TOLERANCE,
        )
        nptest.assert_allclose(
            forward_axis(embodiment), (0.0, 0.0, -1.0), atol=DIRECTION_TOLERANCE
        )

    @given(
        distance=distances,
        depth=st.floats(min_value=0.01, max_value=0.02),
        side_gap=st.floats(min_value=0.03, max_value=0.045),
    )
    @settings(deadline=None)
    def test_leaves_object_through_nearest_surface_given_sensor_inside_object(
        self,
        distance: float,
        depth: float,
        side_gap: float,
    ) -> None:
        # The agent starts inside a cube whose top face is at Z = 0, `depth` below
        # that face. It looks along the +X axis at the cube's +X face, which is
        # further away than the top face but near enough to be in contact range.
        simulator = MuJoCoSimulator(
            agents=[
                partial(
                    SurfaceAgent,
                    agent_id=AGENT_ID,
                    sensor_configs={},
                    position=(CUBE_HALF_SIZE - side_gap, 0.0, -depth),
                    rotation=cast(
                        "QuaternionWXYZ",
                        tuple(Rotation.from_euler("y", -90, degrees=True).as_quat()),
                    ),
                )
            ]
        )
        simulator.add_object(
            "box", position=(0.0, 0.0, -CUBE_HALF_SIZE), scale=(CUBE_HALF_SIZE,) * 3
        )
        embodiment = cast("SurfaceAgent", simulator._agents[AGENT_ID])._embodiment
        reflex = RayCastSurfaceReflex(
            embodiment=embodiment,
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
            contact_range=CONTACT_RANGE,
        )

        reflex.settle(distance)

        nptest.assert_allclose(
            embodiment.position[2], distance, atol=POSITION_TOLERANCE
        )
        nptest.assert_allclose(
            forward_axis(embodiment), (0.0, 0.0, -1.0), atol=DIRECTION_TOLERANCE
        )

    @given(
        distance=distances,
        slide_distance=slide_distances,
        slide_angle=angles,
        roll=angles,
    )
    @settings(deadline=None)
    def test_slides_along_flat_surface_keeping_distance_and_orientation(
        self,
        distance: float,
        slide_distance: float,
        slide_angle: float,
        roll: float,
    ) -> None:
        # The agent starts seated on the top face of a cube, looking down at it.
        agent_rotation = cast(
            "QuaternionWXYZ", tuple(Rotation.from_euler("z", roll).as_quat())
        )
        simulator = MuJoCoSimulator(
            agents=[
                partial(
                    SurfaceAgent,
                    agent_id=AGENT_ID,
                    sensor_configs={},
                    position=(0.0, 0.0, distance),
                    rotation=agent_rotation,
                )
            ]
        )
        simulator.add_object(
            "box", position=(0.0, 0.0, -CUBE_HALF_SIZE), scale=(CUBE_HALF_SIZE,) * 3
        )
        embodiment = cast("SurfaceAgent", simulator._agents[AGENT_ID])._embodiment
        reflex = RayCastSurfaceReflex(
            embodiment=embodiment,
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
        )
        slide_direction = (np.cos(slide_angle), np.sin(slide_angle), 0.0)

        reflex.settle(
            distance, slide_distance=slide_distance, slide_direction=slide_direction
        )

        nptest.assert_allclose(
            embodiment.position,
            (
                slide_distance * slide_direction[0],
                slide_distance * slide_direction[1],
                distance,
            ),
            atol=POSITION_TOLERANCE,
        )
        nptest.assert_allclose(
            Rotation.from_quat(embodiment.rotation).as_matrix(),
            Rotation.from_quat(agent_rotation).as_matrix(),
            atol=DIRECTION_TOLERANCE,
        )

    @given(
        distance=distances,
        obstacle_gap=obstacle_gaps,
        overshoot=slide_margins,
        slide_sign=slide_signs,
    )
    @settings(deadline=None)
    def test_stops_at_and_seats_on_obstacle_in_slide_path(
        self,
        distance: float,
        obstacle_gap: float,
        overshoot: float,
        slide_sign: float,
    ) -> None:
        # The agent starts seated on a floor, looking down at it. A wall rises
        # from the floor further along the +X axis.
        simulator = MuJoCoSimulator(
            agents=[
                partial(
                    SurfaceAgent,
                    agent_id=AGENT_ID,
                    sensor_configs={},
                    position=(0.0, 0.0, distance),
                )
            ]
        )
        simulator.add_object(
            "box", position=(0.0, 0.0, -CUBE_HALF_SIZE), scale=(CUBE_HALF_SIZE,) * 3
        )
        simulator.add_object(
            "box",
            position=(obstacle_gap + distance + CUBE_HALF_SIZE, 0.0, CUBE_HALF_SIZE),
            scale=(CUBE_HALF_SIZE,) * 3,
        )
        embodiment = cast("SurfaceAgent", simulator._agents[AGENT_ID])._embodiment
        reflex = RayCastSurfaceReflex(
            embodiment=embodiment,
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
        )

        reflex.settle(
            distance,
            slide_distance=slide_sign * (obstacle_gap + overshoot),
            slide_direction=(slide_sign, 0.0, 0.0),
        )

        nptest.assert_allclose(
            embodiment.position,
            (obstacle_gap, 0.0, distance),
            atol=POSITION_TOLERANCE,
        )
        nptest.assert_allclose(
            forward_axis(embodiment), (1.0, 0.0, 0.0), atol=DIRECTION_TOLERANCE
        )

    @given(
        distance=distances,
        slide_distance=st.floats(min_value=0.01, max_value=0.1),
        clearance=slide_margins,
    )
    @settings(deadline=None)
    def test_stays_on_surface_given_obstacle_beyond_slide_path(
        self,
        distance: float,
        slide_distance: float,
        clearance: float,
    ) -> None:
        # The agent starts seated on a floor, looking down at it. A wall rises
        # from the floor further along the +X axis.
        simulator = MuJoCoSimulator(
            agents=[
                partial(
                    SurfaceAgent,
                    agent_id=AGENT_ID,
                    sensor_configs={},
                    position=(0.0, 0.0, distance),
                )
            ]
        )
        simulator.add_object(
            "box", position=(0.0, 0.0, -CUBE_HALF_SIZE), scale=(CUBE_HALF_SIZE,) * 3
        )
        simulator.add_object(
            "box",
            position=(
                slide_distance + distance + clearance + CUBE_HALF_SIZE,
                0.0,
                CUBE_HALF_SIZE,
            ),
            scale=(CUBE_HALF_SIZE,) * 3,
        )
        embodiment = cast("SurfaceAgent", simulator._agents[AGENT_ID])._embodiment
        reflex = RayCastSurfaceReflex(
            embodiment=embodiment,
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
        )

        reflex.settle(
            distance, slide_distance=slide_distance, slide_direction=(1.0, 0.0, 0.0)
        )

        nptest.assert_allclose(
            embodiment.position,
            (slide_distance, 0.0, distance),
            atol=POSITION_TOLERANCE,
        )
        nptest.assert_allclose(
            forward_axis(embodiment), (0.0, 0.0, -1.0), atol=DIRECTION_TOLERANCE
        )

    @given(
        distance=distances,
        edge_gap=obstacle_gaps,
        overshoot=slide_margins,
    )
    @settings(deadline=None)
    def test_seats_sensor_back_on_object_given_slide_past_its_edge(
        self,
        distance: float,
        edge_gap: float,
        overshoot: float,
    ) -> None:
        # The agent starts seated on the top face of a cube, looking down at it,
        # `edge_gap` short of the edge the face shares with the cube's +X face.
        simulator = MuJoCoSimulator(
            agents=[
                partial(
                    SurfaceAgent,
                    agent_id=AGENT_ID,
                    sensor_configs={},
                    position=(CUBE_HALF_SIZE - edge_gap, 0.0, distance),
                )
            ]
        )
        simulator.add_object(
            "box", position=(0.0, 0.0, -CUBE_HALF_SIZE), scale=(CUBE_HALF_SIZE,) * 3
        )
        embodiment = cast("SurfaceAgent", simulator._agents[AGENT_ID])._embodiment
        reflex = RayCastSurfaceReflex(
            embodiment=embodiment,
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
        )

        found = reflex.settle(
            distance,
            slide_distance=edge_gap + overshoot,
            slide_direction=(1.0, 0.0, 0.0),
        )

        self.assertTrue(found)
        nptest.assert_allclose(
            surface_distance_ahead(simulator, embodiment),
            distance,
            atol=POSITION_TOLERANCE,
        )


class LookAlongTest(unittest.TestCase):
    @given(rotation=unit_quaternion(), new_forward=unit_vectors())
    def test_returns_rotation_looking_along_new_forward(
        self,
        rotation: QuaternionWXYZ,
        new_forward: npt.NDArray[np.float64],
    ) -> None:
        matrix = Rotation.from_quat(rotation).as_matrix()

        turned = RayCastSurfaceReflex._look_along(matrix, new_forward)

        nptest.assert_allclose(-turned[:, 2], new_forward, atol=POSITION_TOLERANCE)

    @given(rotation=unit_quaternion(), new_forward=unit_vectors())
    def test_returns_rotation_turned_no_further_than_forward_axis_turned(
        self,
        rotation: QuaternionWXYZ,
        new_forward: npt.NDArray[np.float64],
    ) -> None:
        """The trace of a rotation by an angle is 1 + 2 cos(angle)."""
        matrix = Rotation.from_quat(rotation).as_matrix()
        cos_forward_turn = -matrix[:, 2] @ new_forward

        turned = RayCastSurfaceReflex._look_along(matrix, new_forward)

        nptest.assert_allclose(
            np.trace(turned @ matrix.T),
            1 + 2 * cos_forward_turn,
            atol=POSITION_TOLERANCE,
        )
