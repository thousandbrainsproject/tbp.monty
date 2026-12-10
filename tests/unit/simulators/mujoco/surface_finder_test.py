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
from tbp.monty.frameworks.sensors import Resolution2D, SensorConfig, SensorID
from tbp.monty.geometry import Rotation
from tbp.monty.math import ZERO_VECTOR, QuaternionWXYZ, VectorXYZ
from tbp.monty.simulators.mujoco import MuJoCoSimulator
from tbp.monty.simulators.mujoco.agents import Embodiment, SurfaceAgent
from tbp.monty.simulators.mujoco.surface_finder import (
    RayCastSurfaceFinder,
    fibonacci_sphere,
)
from tests.unit.simulators.mujoco.strategies import unit_quaternion

AGENT_ID = AgentID("agent_id_0")

SENSOR_ID = SensorID("sensor_id_0")
RESOLUTION = Resolution2D(width=64, height=64)
"""The agent's own surface sensor. The tests build their own finder, so its field
of view is not the one under test."""

HALF_FOV_TAN = (0.1, 0.06)
"""Half fields of view of the finder under test: horizontally that of a patch at
zoom 10, and narrower vertically so that the two cannot be swapped unnoticed."""

RAYS_PER_SIDE = 5
"""The finder samples its view at -1, -1/2, 0, 1/2 and 1 times `HALF_FOV_TAN`."""

SEARCH_RANGE = 0.5
"""The finder's `search_range` in the tests that pin how far it searches."""

MIN_DISTANCE = 0.01
MAX_DISTANCE = 0.05
"""Bounds on the distance the finder is asked to hold from the surface."""

MIN_SPHERE_RADIUS = 0.025
"""Keeps a sphere `SEARCH_RANGE` away wider than the gaps between search rays."""
MAX_SPHERE_RADIUS = 0.1

MAX_SENSOR_OFFSET = 0.03
"""Bounds each coordinate of the sensor's position relative to the agent."""

CUBE_HALF_SIZE = 0.5
"""Half the side of the cubes that the flat surfaces in these tests are faces of."""

MAX_VIEW_TILT = np.deg2rad(60)
"""How far from head-on the sensor looks at a surface that is in its view."""

POSITION_TOLERANCE = 1e-6
DIRECTION_TOLERANCE = 1e-3
"""Allowed error in each coordinate of a unit vector, about 0.06 degrees."""

distances = st.floats(min_value=MIN_DISTANCE, max_value=MAX_DISTANCE)
sphere_radii = st.floats(min_value=MIN_SPHERE_RADIUS, max_value=MAX_SPHERE_RADIUS)
angles = st.floats(min_value=0.0, max_value=2 * np.pi)
view_tilts = st.floats(min_value=0.0, max_value=MAX_VIEW_TILT)
sensor_offsets = st.tuples(
    st.floats(min_value=-MAX_SENSOR_OFFSET, max_value=MAX_SENSOR_OFFSET),
    st.floats(min_value=-MAX_SENSOR_OFFSET, max_value=MAX_SENSOR_OFFSET),
    st.floats(min_value=-MAX_SENSOR_OFFSET, max_value=MAX_SENSOR_OFFSET),
)
reach_fractions = st.floats(min_value=0.05, max_value=0.95)
"""How far away the surface in view is, as a fraction of the finder's reach of
twice the distance it holds."""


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
    """Measure, independently of the finder, how far the surface ahead is.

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


def rotation_looking_along(
    direction: npt.NDArray[np.float64], roll: float
) -> QuaternionWXYZ:
    """Build an agent rotation, independently of the finder.

    Returns:
        A rotation whose -Z axis is `direction`, rolled by `roll` about it.
    """
    z = -direction
    helper = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(helper, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    x, y = np.cos(roll) * x + np.sin(roll) * y, np.cos(roll) * y - np.sin(roll) * x
    matrix = np.stack([x, y, z], axis=1)
    return cast("QuaternionWXYZ", tuple(Rotation.from_matrix(matrix).as_quat()))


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


sensor_gaps_out_of_view = st.floats(
    min_value=2.1 * MAX_DISTANCE, max_value=0.8 * SEARCH_RANGE
)
"""Beyond the finder's reach of twice the distance it holds, so the sphere is not
in view. Stops short of `SEARCH_RANGE`: only the ray aimed at the sphere's centre
is as short as the gap, and the search rays are a few degrees apart."""

sensor_gaps_beyond_search_range = st.floats(
    min_value=1.3 * SEARCH_RANGE, max_value=2 * SEARCH_RANGE
)
"""Far enough that no slide in these tests brings the sphere into search range."""

sensor_gaps_inside_sphere = st.floats(min_value=0.001, max_value=MIN_SPHERE_RADIUS)
"""Depths below the surface, down to the centre of the smallest sphere."""

slide_distances = st.floats(min_value=-0.1, max_value=0.1)
"""Signed; far smaller than `CUBE_HALF_SIZE`, so a slide stays on the cube's face."""

edge_gaps = st.floats(min_value=0.01, max_value=0.1)
"""How far the sensor starts from the edge of the face it is seated on."""

overshoots = st.floats(min_value=0.001, max_value=0.05)
"""By how much a slide carries the sensor past an edge."""


class TouchSurfaceTest(unittest.TestCase):
    @given(distance=distances, slide_distance=slide_distances)
    @patch("tbp.monty.simulators.mujoco.surface_finder.RayCastSurfaceFinder._set_pose")
    @patch(
        "tbp.monty.simulators.mujoco.surface_finder.RayCastSurfaceFinder"
        "._nearest_surface"
    )
    @patch(
        "tbp.monty.simulators.mujoco.surface_finder.RayCastSurfaceFinder"
        "._surface_in_view"
    )
    @patch("tbp.monty.simulators.mujoco.surface_finder.RayCastSurfaceFinder._pose")
    def test_calls_surface_in_view(
        self,
        pose_mock: MagicMock,
        surface_in_view_mock: MagicMock,
        nearest_surface_mock: MagicMock,
        set_pose_mock: MagicMock,  # noqa: ARG002
        distance: float,
        slide_distance: float,
    ) -> None:
        """The view is taken from where the slide ends, reaching twice `distance`."""
        finder = RayCastSurfaceFinder(
            embodiment=MagicMock(),
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
        )
        pose_mock.return_value = (np.array([1.0, 2.0, 3.0]), sentinel.rotation)
        surface_in_view_mock.return_value = None
        nearest_surface_mock.return_value = None

        finder.touch_surface(
            distance, slide_distance=slide_distance, slide_direction=(0.0, 1.0, 0.0)
        )

        surface_in_view_mock.assert_called_once()
        position, rotation = surface_in_view_mock.call_args.args
        nptest.assert_allclose(position, (1.0, 2.0 + slide_distance, 3.0))
        self.assertIs(rotation, sentinel.rotation)
        self.assertEqual(surface_in_view_mock.call_args.kwargs, {"reach": 2 * distance})

    @patch("tbp.monty.simulators.mujoco.surface_finder.RayCastSurfaceFinder._set_pose")
    @patch(
        "tbp.monty.simulators.mujoco.surface_finder.RayCastSurfaceFinder"
        "._nearest_surface"
    )
    @patch(
        "tbp.monty.simulators.mujoco.surface_finder.RayCastSurfaceFinder"
        "._surface_in_view"
    )
    @patch("tbp.monty.simulators.mujoco.surface_finder.RayCastSurfaceFinder._pose")
    def test_calls_nearest_surface(
        self,
        pose_mock: MagicMock,
        surface_in_view_mock: MagicMock,
        nearest_surface_mock: MagicMock,
        set_pose_mock: MagicMock,  # noqa: ARG002
    ) -> None:
        finder = RayCastSurfaceFinder(
            embodiment=MagicMock(),
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
        )
        position_sentinel = np.array([1.0, 2.0, 3.0])
        pose_mock.return_value = (position_sentinel, sentinel.rotation)
        surface_in_view_mock.return_value = None
        nearest_surface_mock.return_value = None

        finder.touch_surface(MIN_DISTANCE)

        nearest_surface_mock.assert_called_once()
        position, rotation = nearest_surface_mock.call_args.args
        nptest.assert_array_equal(position, position_sentinel)
        self.assertIs(rotation, sentinel.rotation)

    @given(
        distance=distances,
        reach_fraction=reach_fractions,
        tilt=view_tilts,
        azimuth=angles,
        roll=angles,
    )
    @settings(deadline=None)
    def test_seats_sensor_over_point_it_looks_at_on_flat_surface_in_view(
        self,
        distance: float,
        reach_fraction: float,
        tilt: float,
        azimuth: float,
        roll: float,
    ) -> None:
        # The agent looks at the centre of the top face of a cube, which is at
        # the origin, from a direction tilted away from straight down.
        direction = np.array(
            [
                np.sin(tilt) * np.cos(azimuth),
                np.sin(tilt) * np.sin(azimuth),
                -np.cos(tilt),
            ]
        )
        simulator = MuJoCoSimulator(
            agents=[
                partial(
                    SurfaceAgent,
                    agent_id=AGENT_ID,
                    sensor_configs={SENSOR_ID: SensorConfig(resolution=RESOLUTION)},
                    surface_sensor_id=SENSOR_ID,
                    position=cast(
                        "VectorXYZ",
                        tuple(-direction * reach_fraction * 2 * distance),
                    ),
                    rotation=rotation_looking_along(direction, roll),
                )
            ]
        )
        simulator.add_object(
            "box", position=(0.0, 0.0, -CUBE_HALF_SIZE), scale=(CUBE_HALF_SIZE,) * 3
        )
        embodiment = cast("SurfaceAgent", simulator._agents[AGENT_ID])._embodiment
        finder = RayCastSurfaceFinder(
            embodiment=embodiment,
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
        )

        finder.touch_surface(distance)

        nptest.assert_allclose(
            embodiment.position, (0.0, 0.0, distance), atol=POSITION_TOLERANCE
        )
        nptest.assert_allclose(
            forward_axis(embodiment), (0.0, 0.0, -1.0), atol=DIRECTION_TOLERANCE
        )

    @given(
        radius=sphere_radii,
        point_direction=unit_vectors(),
        distance=distances,
        reach_fraction=reach_fractions,
        tilt=view_tilts,
        azimuth=angles,
        roll=angles,
    )
    @settings(deadline=None)
    def test_seats_sensor_at_distance_from_curved_surface_in_view(
        self,
        radius: float,
        point_direction: npt.NDArray[np.float64],
        distance: float,
        reach_fraction: float,
        tilt: float,
        azimuth: float,
        roll: float,
    ) -> None:
        """Checks the stand-off only: the normal is a mean over the view."""
        # The agent looks at a point on a sphere from a direction tilted away from
        # the inward normal there.
        inward = Rotation.from_quat(rotation_looking_along(-point_direction, azimuth))
        direction = inward.as_matrix() @ np.array([np.sin(tilt), 0.0, -np.cos(tilt)])
        sensor = point_direction * radius - direction * reach_fraction * 2 * distance
        simulator = MuJoCoSimulator(
            agents=[
                partial(
                    SurfaceAgent,
                    agent_id=AGENT_ID,
                    sensor_configs={SENSOR_ID: SensorConfig(resolution=RESOLUTION)},
                    surface_sensor_id=SENSOR_ID,
                    position=cast("VectorXYZ", tuple(sensor)),
                    rotation=rotation_looking_along(direction, roll),
                )
            ]
        )
        simulator.add_object("sphere", scale=(radius,) * 3)
        embodiment = cast("SurfaceAgent", simulator._agents[AGENT_ID])._embodiment
        finder = RayCastSurfaceFinder(
            embodiment=embodiment,
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
        )

        finder.touch_surface(distance)

        nptest.assert_allclose(
            surface_distance_ahead(simulator, embodiment),
            distance,
            atol=POSITION_TOLERANCE,
        )

    @given(
        radius=sphere_radii,
        point_direction=unit_vectors(),
        distance=distances,
        reach_fraction=reach_fractions,
        roll=angles,
    )
    @settings(deadline=None)
    def test_seats_sensor_facing_center_of_sphere_it_looks_at_head_on(
        self,
        radius: float,
        point_direction: npt.NDArray[np.float64],
        distance: float,
        reach_fraction: float,
        roll: float,
    ) -> None:
        """The mean normal of a view that is symmetric about the sensor's axis."""
        sensor = point_direction * (radius + reach_fraction * 2 * distance)
        simulator = MuJoCoSimulator(
            agents=[
                partial(
                    SurfaceAgent,
                    agent_id=AGENT_ID,
                    sensor_configs={SENSOR_ID: SensorConfig(resolution=RESOLUTION)},
                    surface_sensor_id=SENSOR_ID,
                    position=cast("VectorXYZ", tuple(sensor)),
                    rotation=rotation_looking_along(-point_direction, roll),
                )
            ]
        )
        simulator.add_object("sphere", scale=(radius,) * 3)
        embodiment = cast("SurfaceAgent", simulator._agents[AGENT_ID])._embodiment
        finder = RayCastSurfaceFinder(
            embodiment=embodiment,
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
        )

        finder.touch_surface(distance)

        nptest.assert_allclose(
            embodiment.position,
            point_direction * (radius + distance),
            atol=POSITION_TOLERANCE,
        )
        nptest.assert_allclose(
            forward_axis(embodiment), -point_direction, atol=DIRECTION_TOLERANCE
        )

    @given(
        distance=distances,
        edge_overhang=st.floats(min_value=0.01, max_value=0.045),
    )
    @settings(deadline=None)
    def test_seats_sensor_over_nearest_point_in_view_given_it_looks_past_an_edge(
        self,
        distance: float,
        edge_overhang: float,
    ) -> None:
        # The agent looks straight down, `distance` above the level of the top
        # face of a cube but just beyond the face's +X edge. Rays that lean back
        # by `HALF_FOV_TAN` and by half of it land on the face; the latter are the
        # shorter. `edge_overhang` is a fraction of `distance`.
        overhang = edge_overhang * distance
        simulator = MuJoCoSimulator(
            agents=[
                partial(
                    SurfaceAgent,
                    agent_id=AGENT_ID,
                    sensor_configs={SENSOR_ID: SensorConfig(resolution=RESOLUTION)},
                    surface_sensor_id=SENSOR_ID,
                    position=(CUBE_HALF_SIZE + overhang, 0.0, distance),
                )
            ]
        )
        simulator.add_object(
            "box", position=(0.0, 0.0, -CUBE_HALF_SIZE), scale=(CUBE_HALF_SIZE,) * 3
        )
        embodiment = cast("SurfaceAgent", simulator._agents[AGENT_ID])._embodiment
        finder = RayCastSurfaceFinder(
            embodiment=embodiment,
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
            rays_per_side=RAYS_PER_SIDE,
        )

        finder.touch_surface(distance)

        nptest.assert_allclose(
            embodiment.position,
            (CUBE_HALF_SIZE + overhang - HALF_FOV_TAN[0] / 2 * distance, 0.0, distance),
            atol=POSITION_TOLERANCE,
        )
        nptest.assert_allclose(
            forward_axis(embodiment), (0.0, 0.0, -1.0), atol=DIRECTION_TOLERANCE
        )

    @given(
        distance=distances,
        height_fraction=st.floats(min_value=0.3, max_value=0.9),
        roll=angles,
    )
    @settings(deadline=None)
    def test_seats_sensor_on_nearest_surface_given_surface_in_view_is_out_of_reach(
        self,
        distance: float,
        height_fraction: float,
        roll: float,
    ) -> None:
        # The agent hovers above the top face of a cube, closer than `distance`,
        # looking along the face. The rays of its view that lean towards the face
        # meet it more than twice `distance` away; the face is nearest straight
        # below the agent.
        simulator = MuJoCoSimulator(
            agents=[
                partial(
                    SurfaceAgent,
                    agent_id=AGENT_ID,
                    sensor_configs={SENSOR_ID: SensorConfig(resolution=RESOLUTION)},
                    surface_sensor_id=SENSOR_ID,
                    position=(0.0, 0.0, height_fraction * distance),
                    rotation=rotation_looking_along(np.array([1.0, 0.0, 0.0]), roll),
                )
            ]
        )
        simulator.add_object(
            "box", position=(0.0, 0.0, -CUBE_HALF_SIZE), scale=(CUBE_HALF_SIZE,) * 3
        )
        embodiment = cast("SurfaceAgent", simulator._agents[AGENT_ID])._embodiment
        finder = RayCastSurfaceFinder(
            embodiment=embodiment,
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
        )

        finder.touch_surface(distance)

        # The search rays are a few degrees apart, so the nearest one need not be
        # exactly vertical.
        nptest.assert_allclose(embodiment.position[:2], (0.0, 0.0), atol=0.1 * distance)
        nptest.assert_allclose(
            embodiment.position[2], distance, atol=POSITION_TOLERANCE
        )
        nptest.assert_allclose(
            forward_axis(embodiment), (0.0, 0.0, -1.0), atol=DIRECTION_TOLERANCE
        )

    @given(
        scene=st.one_of(
            # The sensor starts outside the sphere, looking anywhere.
            sphere_scenes(sensor_gaps=sensor_gaps_out_of_view),
            # The sensor starts inside the sphere.
            sphere_scenes(sensor_gaps=sensor_gaps_inside_sphere, inside=True),
        ),
        distance=distances,
    )
    @settings(deadline=None)
    def test_seats_sensor_at_distance_from_sphere_facing_its_center_given_none_in_view(
        self,
        scene: SphereScene,
        distance: float,
    ) -> None:
        simulator = MuJoCoSimulator(
            agents=[
                partial(
                    SurfaceAgent,
                    agent_id=AGENT_ID,
                    sensor_configs={SENSOR_ID: SensorConfig(resolution=RESOLUTION)},
                    surface_sensor_id=SENSOR_ID,
                    position=scene.agent_position,
                    rotation=scene.agent_rotation,
                )
            ]
        )
        simulator.add_object("sphere", scale=(scene.radius,) * 3)
        embodiment = cast("SurfaceAgent", simulator._agents[AGENT_ID])._embodiment
        finder = RayCastSurfaceFinder(
            embodiment=embodiment,
            sensor_offset=scene.sensor_offset,
            half_fov_tan=HALF_FOV_TAN,
            search_range=SEARCH_RANGE,
        )

        finder.touch_surface(distance)

        sensor = sensor_position(embodiment, scene.sensor_offset)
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
        slide_distance=slide_distances,
        slide_direction=unit_vectors(),
    )
    @settings(deadline=None)
    def test_only_slides_given_no_surface_in_search_range(
        self,
        scene: SphereScene,
        distance: float,
        slide_distance: float,
        slide_direction: npt.NDArray[np.float64],
    ) -> None:
        simulator = MuJoCoSimulator(
            agents=[
                partial(
                    SurfaceAgent,
                    agent_id=AGENT_ID,
                    sensor_configs={SENSOR_ID: SensorConfig(resolution=RESOLUTION)},
                    surface_sensor_id=SENSOR_ID,
                    position=scene.agent_position,
                    rotation=scene.agent_rotation,
                )
            ]
        )
        simulator.add_object("sphere", scale=(scene.radius,) * 3)
        embodiment = cast("SurfaceAgent", simulator._agents[AGENT_ID])._embodiment
        finder = RayCastSurfaceFinder(
            embodiment=embodiment,
            sensor_offset=scene.sensor_offset,
            half_fov_tan=HALF_FOV_TAN,
            search_range=SEARCH_RANGE,
        )

        finder.touch_surface(
            distance,
            slide_distance=slide_distance,
            slide_direction=cast("VectorXYZ", tuple(slide_direction)),
        )

        nptest.assert_allclose(
            embodiment.position,
            np.array(scene.agent_position) + slide_distance * slide_direction,
            atol=POSITION_TOLERANCE,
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
            agents=[
                partial(
                    SurfaceAgent,
                    agent_id=AGENT_ID,
                    sensor_configs={SENSOR_ID: SensorConfig(resolution=RESOLUTION)},
                    surface_sensor_id=SENSOR_ID,
                )
            ]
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
        finder = RayCastSurfaceFinder(
            embodiment=embodiment,
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
            search_range=SEARCH_RANGE,
        )

        finder.touch_surface(distance)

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
        # further away than the top face but near enough to be in view.
        simulator = MuJoCoSimulator(
            agents=[
                partial(
                    SurfaceAgent,
                    agent_id=AGENT_ID,
                    sensor_configs={SENSOR_ID: SensorConfig(resolution=RESOLUTION)},
                    surface_sensor_id=SENSOR_ID,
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
        finder = RayCastSurfaceFinder(
            embodiment=embodiment,
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
        )

        finder.touch_surface(distance)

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
                    sensor_configs={SENSOR_ID: SensorConfig(resolution=RESOLUTION)},
                    surface_sensor_id=SENSOR_ID,
                    position=(0.0, 0.0, distance),
                    rotation=agent_rotation,
                )
            ]
        )
        simulator.add_object(
            "box", position=(0.0, 0.0, -CUBE_HALF_SIZE), scale=(CUBE_HALF_SIZE,) * 3
        )
        embodiment = cast("SurfaceAgent", simulator._agents[AGENT_ID])._embodiment
        finder = RayCastSurfaceFinder(
            embodiment=embodiment,
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
        )
        slide_direction = (np.cos(slide_angle), np.sin(slide_angle), 0.0)

        finder.touch_surface(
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
        edge_gap=edge_gaps,
        overshoot=overshoots,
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
                    sensor_configs={SENSOR_ID: SensorConfig(resolution=RESOLUTION)},
                    surface_sensor_id=SENSOR_ID,
                    position=(CUBE_HALF_SIZE - edge_gap, 0.0, distance),
                )
            ]
        )
        simulator.add_object(
            "box", position=(0.0, 0.0, -CUBE_HALF_SIZE), scale=(CUBE_HALF_SIZE,) * 3
        )
        embodiment = cast("SurfaceAgent", simulator._agents[AGENT_ID])._embodiment
        finder = RayCastSurfaceFinder(
            embodiment=embodiment,
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
        )

        finder.touch_surface(
            distance,
            slide_distance=edge_gap + overshoot,
            slide_direction=(1.0, 0.0, 0.0),
        )

        nptest.assert_allclose(
            surface_distance_ahead(simulator, embodiment),
            distance,
            atol=POSITION_TOLERANCE,
        )


RAY_COUNT = RAYS_PER_SIDE**2
"""The number of rays the finder casts through its view."""

opposed_normals = st.lists(unit_vectors(), min_size=1, max_size=RAY_COUNT // 2)
"""Each is seen along with its opposite, as when looking down a slot too deep to
see the bottom of: the two walls face each other."""


class SurfaceInViewTest(unittest.TestCase):
    @given(normals=opposed_normals)
    @patch("tbp.monty.simulators.mujoco.surface_finder.RayCastSurfaceFinder._cast")
    def test_returns_none_given_normals_in_view_cancel_out(
        self,
        cast_mock: MagicMock,
        normals: list[npt.NDArray[np.float64]],
    ) -> None:
        """Surfaces whose mean normal has no direction cannot be seated on."""
        finder = RayCastSurfaceFinder(
            embodiment=MagicMock(),
            sensor_offset=ZERO_VECTOR,
            half_fov_tan=HALF_FOV_TAN,
            rays_per_side=RAYS_PER_SIDE,
        )
        ray_normals = np.zeros((RAY_COUNT, 3))
        ray_normals[: len(normals)] = normals
        ray_normals[len(normals) : 2 * len(normals)] = -np.array(normals)
        visible = np.arange(RAY_COUNT) < 2 * len(normals)
        ray_distances = np.where(visible, MIN_DISTANCE, np.inf)
        cast_mock.return_value = (ray_distances, ray_normals, visible)

        surface = finder._surface_in_view(
            np.zeros(3), np.eye(3), reach=2 * MIN_DISTANCE
        )

        self.assertIsNone(surface)


class LookAlongTest(unittest.TestCase):
    @given(rotation=unit_quaternion(), new_forward=unit_vectors())
    def test_returns_rotation_looking_along_new_forward(
        self,
        rotation: QuaternionWXYZ,
        new_forward: npt.NDArray[np.float64],
    ) -> None:
        matrix = Rotation.from_quat(rotation).as_matrix()

        turned = RayCastSurfaceFinder._look_along(matrix, new_forward)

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

        turned = RayCastSurfaceFinder._look_along(matrix, new_forward)

        nptest.assert_allclose(
            np.trace(turned @ matrix.T),
            1 + 2 * cos_forward_turn,
            atol=POSITION_TOLERANCE,
        )
