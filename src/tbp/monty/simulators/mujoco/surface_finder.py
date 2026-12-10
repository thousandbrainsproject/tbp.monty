# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Works out where a surface agent ends up when told to touch a surface.

This is simulator-side code: Monty only issues ``TouchSurface`` and
``SlideAlongSurface`` actions, and the MuJoCo surface agent uses this module to
carry them out. Monty decides where to go along the surface; this finds the pose
that puts the sensor at a fixed distance from the surface, looking down the
surface normal, and moves the agent there.

The surface is measured with ray casts through the field of view of the sensor
being seated, which is the depth that sensor would observe without rendering it.
Other directions are only looked in when that view is empty. Nothing here is noisy
or random, and the agent is moved once, straight to the pose that was found.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, cast

import mujoco
import numpy as np
import numpy.typing as npt

from tbp.monty.geometry import Rotation

if TYPE_CHECKING:
    from tbp.monty.math import QuaternionWXYZ, VectorXYZ
    from tbp.monty.simulators.mujoco.agents import Embodiment

__all__ = ["SurfaceFinder"]

logger = logging.getLogger(__name__)


def fibonacci_sphere(n: int) -> npt.NDArray[np.float64]:
    """Return `n` unit vectors spread evenly over the sphere.

    Args:
        n: Number of directions.

    Returns:
        Array of shape (n, 3).
    """
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5**0.5) * i
    return np.stack(
        [np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1
    )


_SEARCH_DIRECTIONS = fibonacci_sphere(6000)
"""Where to look for a surface that is not in view; about 2.6 degrees apart."""

_MIN_MEAN_NORMAL_LENGTH = 1e-9
"""A mean of unit normals shorter than this has no usable direction: the normals
cancelled out, as those of two walls facing each other do."""

_MIN_TURN_AXIS_LENGTH = 1e-12
"""The cross product of two unit vectors is shorter than this when they are
parallel or opposite, and then it does not give an axis to turn about."""


class SurfaceFinder:
    """Seats a sensor on a surface using ray casts.

    The sensor is assumed to look along the agent's -Z axis from `sensor_offset`,
    i.e. the sensor body is not pitched relative to the agent. That is how the
    surface agent has always been used.
    """

    def __init__(
        self,
        embodiment: Embodiment,
        sensor_offset: VectorXYZ,
        half_fov_tan: tuple[float, float],
        search_range: float = 1.0,
    ) -> None:
        """Initialize the finder.

        Args:
            embodiment: The agent's embodiment in the simulator.
            sensor_offset: Position of the surface sensor relative to the agent.
            half_fov_tan: Tangents of half the sensor's horizontal and vertical
                fields of view.
            search_range: How far away a surface that is not in view is looked for.
        """
        self._embodiment = embodiment
        self._sensor_offset = np.array(sensor_offset, dtype=np.float64)
        self._search_range = search_range

        # For each ray through the sensor's field of view, the tangents of its
        # horizontal and vertical angles from the direction the sensor looks in.
        rays_per_side = 5
        grid = np.linspace(-1.0, 1.0, rays_per_side)
        self._rays_in_fov = np.array(
            [(u * half_fov_tan[0], v * half_fov_tan[1]) for v in grid for u in grid]
        )

    def touch_surface(self, standoff_distance: float) -> None:
        """Seat the sensor `standoff_distance` away from the surface.

        The sensor is seated on the surface in its view. If there is none within
        twice `standoff_distance`, it is seated on the surface straight ahead, or
        failing that on the nearest surface in any direction. If there is no
        surface within search range either, the sensor stays where it is.

        Args:
            standoff_distance: The distance to hold between the sensor and the
                surface.
        """
        rotation_matrix = Rotation.from_quat(self._embodiment.rotation).as_matrix()
        agent_position = np.array(self._embodiment.position, dtype=np.float64)
        sensor_position = agent_position + rotation_matrix @ self._sensor_offset

        surface = self._surface_in_view(
            sensor_position, rotation_matrix, reach=2 * standoff_distance
        )
        if surface is None:
            surface = self._nearest_surface(sensor_position, rotation_matrix)
            if surface is None:
                logger.debug("No surface within %s of the sensor", self._search_range)
                return

        point, normal = surface
        new_rotation_matrix = self._align_forward_axis(rotation_matrix, -normal)
        new_sensor_position = point + normal * standoff_distance
        new_agent_position = (
            new_sensor_position - new_rotation_matrix @ self._sensor_offset
        )
        self._embodiment.set_pose(
            cast("VectorXYZ", tuple(new_agent_position)),
            cast(
                "QuaternionWXYZ",
                tuple(Rotation.from_matrix(new_rotation_matrix).as_quat()),
            ),
        )

    def _cast(
        self,
        origin: npt.NDArray[np.float64],
        ray_directions: npt.NDArray[np.float64],
        cutoff: float,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
        """Cast rays from `origin`.

        Args:
            origin: Where the rays start.
            ray_directions: Unit vectors, shape (n, 3).
            cutoff: Surfaces further away than this are ignored.

        Returns:
            For each ray: the distance to the first surface (infinite if there is
            none), that surface's outward normal, and whether the ray meets the
            surface from the outside. A ray also reports surfaces met from inside
            an object, which the sensor would not see because the renderer culls
            back faces.
        """
        sim = self._embodiment.sim
        ray_directions = np.ascontiguousarray(ray_directions, dtype=np.float64)
        n = len(ray_directions)
        geom_ids = np.full(n, -1, dtype=np.int32)
        distances = np.full(n, -1.0, dtype=np.float64)
        normals = np.zeros((n, 3), dtype=np.float64)
        mujoco.mj_multiRay(
            sim.model,
            sim.data,
            np.ascontiguousarray(origin, dtype=np.float64),
            ray_directions.reshape(-1),
            None,  # no geom group filtering
            1,  # include static geoms
            -1,  # do not exclude any body
            geom_ids,
            distances,
            normals.reshape(-1),
            n,
            cutoff,
        )
        # The cutoff only spares MuJoCo from testing geoms that are wholly out of
        # range, so a ray can still report a surface beyond it.
        hit = (distances >= 0) & (distances <= cutoff)
        distances = np.where(hit, distances, np.inf)
        visible = hit & (np.einsum("ij,ij->i", normals, ray_directions) < 0)
        return distances, normals, visible

    def _surface_in_view(
        self,
        position: npt.NDArray[np.float64],
        rotation_matrix: npt.NDArray[np.float64],
        reach: float,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
        """Find the surface the sensor sees from `position`.

        Returns:
            The point to seat on and the unit surface normal there, or None if
            the sensor sees no surface within `reach`. The point is where the
            sensor is looking, or the nearest point in view if that is off the
            surface. The normal is the mean over the field of view.
        """
        right, up, forward = (
            rotation_matrix[:, 0],
            rotation_matrix[:, 1],
            -rotation_matrix[:, 2],
        )
        # One ray per point of a grid over the field of view: the direction the
        # sensor looks in, tilted sideways and vertically by the ray's tangents.
        sideways = self._rays_in_fov[:, :1] * right
        vertical = self._rays_in_fov[:, 1:] * up
        ray_directions = forward + sideways + vertical
        ray_directions /= np.linalg.norm(ray_directions, axis=1, keepdims=True)
        distances, normals, visible = self._cast(position, ray_directions, reach)
        if not visible.any():
            return None

        normal = normals[visible].mean(axis=0)
        length = np.linalg.norm(normal)
        if length < _MIN_MEAN_NORMAL_LENGTH:
            return None

        center = len(ray_directions) // 2
        if visible[center]:
            target = center
        else:
            target = int(np.argmin(np.where(visible, distances, np.inf)))
        return position + ray_directions[target] * distances[target], normal / length

    def _nearest_surface(
        self,
        position: npt.NDArray[np.float64],
        rotation_matrix: npt.NDArray[np.float64],
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
        """Find a surface that is not in view.

        Returns:
            The point to seat on and the unit surface normal there, or None if
            there is no surface within search range. The point is straight ahead
            if the sensor can see a surface there, and otherwise the nearest one
            in any direction. The latter may be the inside of an object that the
            sensor has ended up in, which seating on then leaves.
        """
        ray_directions = np.vstack(
            [-rotation_matrix[:, 2][None, :], _SEARCH_DIRECTIONS]
        )
        distances, normals, visible = self._cast(
            position, ray_directions, self._search_range
        )
        target = 0 if visible[0] else int(np.argmin(distances))
        if not np.isfinite(distances[target]):
            return None
        return position + ray_directions[target] * distances[target], normals[target]

    @staticmethod
    def _align_forward_axis(
        rotation_matrix: npt.NDArray[np.float64], new_forward: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """Turn an orientation so that its forward (-Z) axis is `new_forward`.

        The turn is the smallest one that does so: about the axis perpendicular
        to the old and new forward directions, which adds no roll.

        Args:
            rotation_matrix: The orientation to turn.
            new_forward: Unit vector for the forward axis to point along.

        Returns:
            The turned orientation, as a rotation matrix.
        """
        forward = -rotation_matrix[:, 2]
        turn_axis = np.cross(forward, new_forward)
        sin_turn = np.linalg.norm(turn_axis)
        cos_turn = float(np.clip(np.dot(forward, new_forward), -1.0, 1.0))
        if sin_turn < _MIN_TURN_AXIS_LENGTH:
            if cos_turn > 0:
                # Already facing that way.
                return rotation_matrix
            # Facing the opposite way: turn around about the agent's up axis.
            rotation_vector = rotation_matrix[:, 1] * np.pi
        else:
            rotation_vector = turn_axis / sin_turn * np.arctan2(sin_turn, cos_turn)
        return Rotation.from_rotvec(rotation_vector).as_matrix() @ rotation_matrix
