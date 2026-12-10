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
        rays_per_side: int = 5,
    ) -> None:
        """Initialize the finder.

        Args:
            embodiment: The agent's embodiment in the simulator.
            sensor_offset: Position of the surface sensor relative to the agent.
            half_fov_tan: Tangents of half the sensor's horizontal and vertical
                fields of view.
            search_range: How far away a surface that is not in view is looked for.
            rays_per_side: The sensor's field of view is sampled with a square
                grid of this many rays per side.
        """
        self._embodiment = embodiment
        self._sensor_offset = np.array(sensor_offset, dtype=np.float64)
        self._search_range = search_range

        grid = np.linspace(-1.0, 1.0, rays_per_side)
        self._view = np.array(
            [(u * half_fov_tan[0], v * half_fov_tan[1]) for v in grid for u in grid]
        )

    def touch_surface(
        self,
        standoff_distance: float,
        slide_distance: float = 0.0,
        slide_direction: VectorXYZ = (0.0, 0.0, 0.0),
    ) -> None:
        """Slide, then seat the sensor `standoff_distance` away from the surface.

        The sensor is seated on the surface in its view. If there is none within
        twice `standoff_distance`, it is seated on the surface straight ahead, or
        failing that on the nearest surface in any direction. If there is no
        surface within search range either, the sensor stays where the slide left
        it.

        Args:
            standoff_distance: The distance to hold between the sensor and the
                surface.
            slide_distance: How far to move before seating.
            slide_direction: Unit vector in world coordinates to move along.
        """
        position, mat = self._pose()
        position = position + slide_distance * np.array(slide_direction, dtype=float)

        surface = self._surface_in_view(position, mat, reach=2 * standoff_distance)
        if surface is None:
            surface = self._nearest_surface(position, mat)
        if surface is None:
            logger.debug("No surface within %s of the sensor", self._search_range)
            self._set_pose(position, mat)
            return

        point, normal = surface
        self._set_pose(
            point + normal * standoff_distance, self._look_along(mat, -normal)
        )

    def _pose(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return the sensor position and the agent's rotation matrix."""
        mat = Rotation.from_quat(self._embodiment.rotation).as_matrix()
        position = np.array(self._embodiment.position, dtype=np.float64)
        return position + mat @ self._sensor_offset, mat

    def _set_pose(
        self, sensor_position: npt.NDArray[np.float64], mat: npt.NDArray[np.float64]
    ) -> None:
        position = sensor_position - mat @ self._sensor_offset
        self._embodiment.set_pose(
            cast("VectorXYZ", tuple(position)),
            cast("QuaternionWXYZ", tuple(Rotation.from_matrix(mat).as_quat())),
        )

    def _cast(
        self,
        origin: npt.NDArray[np.float64],
        directions: npt.NDArray[np.float64],
        cutoff: float,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
        """Cast rays from `origin`.

        Args:
            origin: Where the rays start.
            directions: Unit vectors, shape (n, 3).
            cutoff: Surfaces further away than this are ignored.

        Returns:
            For each ray: the distance to the first surface (infinite if there is
            none), that surface's outward normal, and whether the ray meets the
            surface from the outside. A ray also reports surfaces met from inside
            an object, which the sensor would not see because the renderer culls
            back faces.
        """
        sim = self._embodiment.sim
        directions = np.ascontiguousarray(directions, dtype=np.float64)
        n = len(directions)
        geom_ids = np.full(n, -1, dtype=np.int32)
        distances = np.full(n, -1.0, dtype=np.float64)
        normals = np.zeros((n, 3), dtype=np.float64)
        mujoco.mj_multiRay(
            sim.model,
            sim.data,
            np.ascontiguousarray(origin, dtype=np.float64),
            directions.reshape(-1),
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
        visible = hit & (np.einsum("ij,ij->i", normals, directions) < 0)
        return distances, normals, visible

    def _surface_in_view(
        self,
        position: npt.NDArray[np.float64],
        mat: npt.NDArray[np.float64],
        reach: float,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
        """Find the surface the sensor sees from `position`.

        Returns:
            The point to seat on and the unit surface normal there, or None if
            the sensor sees no surface within `reach`. The point is where the
            sensor is looking, or the nearest point in view if that is off the
            surface. The normal is the mean over the field of view.
        """
        right, up, forward = mat[:, 0], mat[:, 1], -mat[:, 2]
        directions = forward + self._view[:, :1] * right + self._view[:, 1:] * up
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        distances, normals, visible = self._cast(position, directions, reach)
        if not visible.any():
            return None

        normal = normals[visible].mean(axis=0)
        length = np.linalg.norm(normal)
        if length < 1e-9:
            return None

        center = len(directions) // 2
        if visible[center]:
            target = center
        else:
            target = int(np.argmin(np.where(visible, distances, np.inf)))
        return position + directions[target] * distances[target], normal / length

    def _nearest_surface(
        self, position: npt.NDArray[np.float64], mat: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
        """Find a surface that is not in view.

        Returns:
            The point to seat on and the unit surface normal there, or None if
            there is no surface within search range. The point is straight ahead
            if the sensor can see a surface there, and otherwise the nearest one
            in any direction. The latter may be the inside of an object that the
            sensor has ended up in, which seating on then leaves.
        """
        directions = np.vstack([-mat[:, 2][None, :], _SEARCH_DIRECTIONS])
        distances, normals, visible = self._cast(
            position, directions, self._search_range
        )
        target = 0 if visible[0] else int(np.argmin(distances))
        if not np.isfinite(distances[target]):
            return None
        return position + directions[target] * distances[target], normals[target]

    @staticmethod
    def _look_along(
        mat: npt.NDArray[np.float64], new_forward: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """Rotate `mat` as little as possible so that its -Z axis is `new_forward`.

        Returns:
            The rotated matrix.
        """
        forward = -mat[:, 2]
        axis = np.cross(forward, new_forward)
        sin = np.linalg.norm(axis)
        cos = float(np.clip(np.dot(forward, new_forward), -1.0, 1.0))
        if sin < 1e-12:
            if cos > 0:
                return mat
            # Facing the opposite way: turn around about the agent's up axis.
            rotvec = mat[:, 1] * np.pi
        else:
            rotvec = axis / sin * np.arctan2(sin, cos)
        return Rotation.from_rotvec(rotvec).as_matrix() @ mat
