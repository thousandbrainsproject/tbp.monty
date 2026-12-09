# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Ray-cast reflex that keeps a surface agent's sensor seated on a surface.

This is what executes a ``SettleOnSurface`` action inside the simulator. It does
the job that Monty's "motor-only steps" used to do with rendered observations:
hold the sensor at a fixed distance from the surface, looking down the surface
normal, and find the surface again when it is lost.

The reflex senses with ray casts instead of camera renders, so it needs no sensor
module, no noise model and no random numbers, and all of its internal movements
happen within a single environment step.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, cast

import mujoco
import numpy as np

from tbp.monty.geometry import Rotation

if TYPE_CHECKING:
    from tbp.monty.math import QuaternionWXYZ, VectorXYZ
    from tbp.monty.simulators.mujoco.agents import Embodiment

__all__ = ["RayCastSurfaceReflex"]

logger = logging.getLogger(__name__)


def fibonacci_sphere(n: int) -> np.ndarray:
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


# Search directions, tried in order until one of them sees a surface. The coarse
# set has an angular spacing of about 8 degrees, the fine one about 2.5 degrees.
_SEARCH_DIRECTIONS = (fibonacci_sphere(600), fibonacci_sphere(6000))


class RayCastSurfaceReflex:
    """Seats a sensor on the nearest surface using ray casts.

    The sensor is assumed to look along the agent's -Z axis from `sensor_offset`,
    i.e. the sensor body is not pitched relative to the agent. That is how the
    surface agent has always been used.
    """

    def __init__(
        self,
        embodiment: Embodiment,
        sensor_offset: VectorXYZ,
        half_fov_tan: tuple[float, float],
        contact_range: float = 0.05,
        search_range: float = 1.0,
        rays_per_side: int = 5,
    ) -> None:
        """Initialize the reflex.

        Args:
            embodiment: The agent's embodiment in the simulator.
            sensor_offset: Position of the surface sensor relative to the agent.
            half_fov_tan: Tangents of half the sensor's horizontal and vertical
                fields of view. They define the footprint over which the surface
                normal is estimated.
            contact_range: Beyond this distance the sensor is off the surface.
            search_range: How far away a lost surface is looked for.
            rays_per_side: The sensor footprint is sampled with a square grid of
                this many rays per side.
        """
        self._embodiment = embodiment
        self._sensor_offset = np.array(sensor_offset, dtype=np.float64)
        self._contact_range = contact_range
        self._search_range = search_range

        grid = np.linspace(-1.0, 1.0, rays_per_side)
        self._fan = np.array(
            [(u * half_fov_tan[0], v * half_fov_tan[1]) for v in grid for u in grid]
        )
        self._fan_center = len(self._fan) // 2

    def settle(
        self,
        distance: float,
        slide_distance: float = 0.0,
        slide_direction: VectorXYZ = (0.0, 0.0, 0.0),
    ) -> bool:
        """Slide, then seat the sensor `distance` away from the surface.

        Args:
            distance: The distance to hold between the sensor and the surface.
            slide_distance: How far to move before seating.
            slide_direction: Unit vector in world coordinates to move along.

        Returns:
            Whether the sensor ended up seated on a surface.
        """
        reach = max(self._contact_range, 2 * distance)
        if slide_distance != 0.0:
            self._slide(
                np.array(slide_direction, dtype=np.float64), slide_distance, distance
            )
        if self._seat(distance, reach):
            return True
        return self._search(distance, reach)

    # ------------------------------------------------------------------ sensing

    def _pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the sensor position and the agent's rotation matrix."""
        mat = Rotation.from_quat(self._embodiment.rotation).as_matrix()
        position = np.array(self._embodiment.position, dtype=np.float64)
        return position + mat @ self._sensor_offset, mat

    def _set_pose(self, sensor_position: np.ndarray, mat: np.ndarray) -> None:
        position = sensor_position - mat @ self._sensor_offset
        self._embodiment.set_pose(
            cast("VectorXYZ", tuple(position)),
            cast("QuaternionWXYZ", tuple(Rotation.from_matrix(mat).as_quat())),
        )

    def _cast(
        self, origin: np.ndarray, directions: np.ndarray, cutoff: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cast rays from `origin`.

        Args:
            origin: Where the rays start.
            directions: Unit vectors, shape (n, 3).
            cutoff: Geoms further away than this are ignored.

        Returns:
            Distance to the first surface along each ray, its outward normal, and
            whether a surface was hit from the outside. A ray cast also reports
            surfaces hit from the inside of a mesh, which a camera would not see
            because the renderer culls back faces.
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
        hit = (distances >= 0) & (distances <= cutoff)
        front = hit & (np.einsum("ij,ij->i", normals, directions) < 0)
        return distances, normals, front

    def _surface_in_view(
        self, position: np.ndarray, mat: np.ndarray, reach: float
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Find the surface under the sensor.

        Returns:
            The point to seat on and the unit surface normal there (pointing at
            the sensor), or None if the sensor sees no surface within reach.
        """
        right, up, forward = mat[:, 0], mat[:, 1], -mat[:, 2]
        directions = forward + self._fan[:, :1] * right + self._fan[:, 1:] * up
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        distances, normals, front = self._cast(position, directions, reach)
        if not front.any():
            return None
        points = position + directions[front] * distances[front][:, None]

        if front[self._fan_center]:
            center = self._fan_center
            point = position + directions[center] * distances[center]
        else:
            # Only part of the footprint is on a surface: aim for its nearest point.
            point = points[np.argmin(distances[front])]

        normal = normals[front].mean(axis=0)
        length = np.linalg.norm(normal)
        if length < 1e-9:
            return None
        normal /= length

        # Prefer a plane fit over the footprint to the geometric normals of the
        # faces that were hit. It smooths over mesh facets, as the sensor module's
        # estimate from the rendered patch does. Fall back when the fit is poorly
        # conditioned, e.g. across an edge.
        if len(points) >= 6:
            _, singular_values, vt = np.linalg.svd(
                points - points.mean(axis=0), full_matrices=False
            )
            if (
                singular_values[1] > 1e-9
                and singular_values[2] / singular_values[1] < 0.3
            ):
                fit = vt[-1] if np.dot(vt[-1], normal) > 0 else -vt[-1]
                if np.dot(fit, normal) > 0.7:
                    normal = fit
        return point, normal

    # ------------------------------------------------------------------- acting

    @staticmethod
    def _look_along(mat: np.ndarray, new_forward: np.ndarray) -> np.ndarray:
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

    def _seat(
        self,
        distance: float,
        reach: float,
        max_iterations: int = 4,
        tolerance_degrees: float = 0.25,
    ) -> bool:
        """Stand off from the surface in view, looking down its normal.

        Returns:
            False if no surface is in view, or the stand-off pose would not see it.
        """
        position, mat = self._pose()
        for _ in range(max_iterations):
            found = self._surface_in_view(position, mat, reach)
            if found is None:
                return False
            point, normal = found
            new_position = point + normal * distance
            # The stand-off pose must be outside the object and able to see it.
            _, _, front = self._cast(new_position, -normal[None, :], reach)
            if not front[0]:
                return False
            turned = np.degrees(
                np.arccos(np.clip(np.dot(-mat[:, 2], -normal), -1.0, 1.0))
            )
            mat = self._look_along(mat, -normal)
            position = new_position
            self._set_pose(position, mat)
            if turned < tolerance_degrees:
                break
        return True

    def _search(self, distance: float, reach: float) -> bool:
        """Go to the nearest visible surface within search range and seat on it.

        Returns:
            Whether the sensor ended up seated on a surface.
        """
        position, mat = self._pose()
        forward = -mat[:, 2]
        for sphere in _SEARCH_DIRECTIONS:
            directions = np.vstack([forward[None, :], sphere])
            distances, _, front = self._cast(position, directions, self._search_range)
            hit = (distances >= 0) & (distances <= self._search_range)
            if hit.any():
                break
        else:
            logger.debug("No surface within %s of the sensor", self._search_range)
            return False

        nearest = np.flatnonzero(hit)[np.argmin(distances[hit])]
        if not front[nearest]:
            # The nearest surface is seen from behind, so the sensor is inside an
            # object. Leave through that surface and turn around to face it.
            out = directions[nearest]
            position = position + out * (distances[nearest] + distance)
            mat = self._look_along(mat, -out)
        else:
            # Straight ahead wins if it sees a surface, otherwise the nearest one.
            target = 0 if front[0] else nearest
            position = position + directions[target] * (distances[target] - distance)
            mat = self._look_along(mat, directions[target])
        self._set_pose(position, mat)
        return self._seat(distance, reach)

    def _slide(self, direction: np.ndarray, slide_distance: float, distance: float):
        """Move along `direction`, stopping at and facing anything in the way."""
        position, mat = self._pose()
        if slide_distance < 0:
            direction, slide_distance = -direction, -slide_distance
        cutoff = slide_distance + distance
        distances, _, front = self._cast(position, direction[None, :], cutoff)
        if front[0]:
            position = position + direction * max(distances[0] - distance, 0.0)
            mat = self._look_along(mat, direction)
        else:
            position = position + direction * slide_distance
        self._set_pose(position, mat)
