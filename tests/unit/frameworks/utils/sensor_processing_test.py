# Copyright 2025-2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

import unittest
from dataclasses import dataclass
from unittest.mock import Mock

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import assume, example, given
from hypothesis import strategies as st

from tbp.monty.frameworks.utils.sensor_processing import (
    FLAT_THRESHOLD,
    arc_from_projection,
    directional_curvature,
    point_pair_features,
    principal_curvatures,
    surface_normal_total_least_squares,
)
from tbp.monty.frameworks.utils.spatial_arithmetics import (
    get_angle_between,
    normalize,
)
from tbp.monty.geometry import Rotation
from tbp.monty.math import DEFAULT_TOLERANCE
from tests.strategies.geometry import rotation
from tests.strategies.sensor_patches import (
    CurvedPatch,
    curved_patch,
    keep_on_object,
)
from tests.unit.frameworks.utils.spatial_arithmetics_test import (
    nonzero_orthogonal_vectors,
)

# Max tangent-plane displacement per step (meters).
MAX_PROJ = 0.05

# Curvature is reciprocal of the radius, thus 1e3 corresponds
# to 1 mm radius (sharp edge)
MIN_K = -1e3
MAX_K = 1e3

projections = st.floats(min_value=-MAX_PROJ, max_value=MAX_PROJ) | st.just(0.0)
curvatures = st.floats(min_value=-MAX_K, max_value=MAX_K) | st.just(0.0)


@st.composite
def regime_params(draw, min_kp, max_kp):
    """Generate (tangent_projection, curvature) targeting a specific |k*p| regime.

    Draws a product kp in [min_kp, max_kp], then factors it into curvature k
    and projection p = kp/k. A random sign is applied to the projection.

    Returns:
        Tuple of (tangent_projection, curvature).
    """
    kp = draw(st.floats(min_value=min_kp, max_value=max_kp))
    min_k = max(kp / MAX_PROJ, 0.01)
    k = draw(st.floats(min_value=min_k, max_value=MAX_K))
    p = kp / k
    sign = draw(st.sampled_from([-1, 1]))
    return sign * p, k


flat_params = regime_params(min_kp=0, max_kp=FLAT_THRESHOLD - DEFAULT_TOLERANCE)
out_of_bound_params = regime_params(min_kp=1.0 + DEFAULT_TOLERANCE, max_kp=2.0)


@st.composite
def orthonormal_vectors(draw):
    v, n = draw(nonzero_orthogonal_vectors())
    return normalize(v), n


@st.composite
def curvature_values(draw):
    k1 = draw(st.floats(min_value=MIN_K, max_value=MAX_K))
    k2 = draw(st.floats(min_value=MIN_K, max_value=MAX_K))
    assume(k1 >= k2)
    return k1, k2


class ComputeArcFromTangentProjectionTest(unittest.TestCase):
    def test_known_correction(self):
        # k=1, p=0.5 => arcsin(0.5)/1 = pi/6 (~0.52)
        result = arc_from_projection(0.5, curvature=1.0)
        np.testing.assert_allclose(result, np.pi / 6)

    def test_out_of_bounds_params_edge_case(self):
        # kp = 1.0 exactly: guard fires, returns projection unchanged
        assert arc_from_projection(1.0, curvature=1.0) == 1.0

    @given(tangent_projection=projections, curvature=curvatures)
    def test_corrected_length_geq_projection(self, tangent_projection, curvature):
        result = arc_from_projection(tangent_projection, curvature)
        assert abs(result) >= abs(tangent_projection)

    @given(tangent_projection=projections, curvature=curvatures)
    @example(tangent_projection=0.0, curvature=2.0)
    def test_sign_preservation(self, tangent_projection, curvature):
        result = arc_from_projection(tangent_projection, curvature)
        if tangent_projection > 0.0:
            assert result > 0.0
        elif tangent_projection < 0:
            assert result < 0.0
        else:
            assert result == 0.0

    @given(tangent_projection=projections, curvature=curvatures)
    def test_negating_projection_negates_result(self, tangent_projection, curvature):
        pos = arc_from_projection(tangent_projection, curvature)
        neg = arc_from_projection(-tangent_projection, curvature)
        assert neg == -1.0 * pos

    @given(tangent_projection=projections, curvature=curvatures)
    def test_curvature_sign_does_not_affect_result(self, tangent_projection, curvature):
        pos_k = arc_from_projection(tangent_projection, curvature)
        neg_k = arc_from_projection(tangent_projection, -curvature)
        assert pos_k == neg_k

    @given(params=flat_params)
    def test_flat_bypass_returns_projection(self, params):
        tangent_projection, curvature = params
        result = arc_from_projection(tangent_projection, curvature)
        assert result == tangent_projection

    @given(params=out_of_bound_params)
    def test_out_of_bounds_returns_projection(self, params):
        tangent_projection, curvature = params
        result = arc_from_projection(tangent_projection, curvature)
        assert result == tangent_projection


class DirectionalCurvatureTest(unittest.TestCase):
    @given(vectors=orthonormal_vectors(), ks=curvature_values())
    def test_zero_direction_returns_zero(self, vectors, ks):
        pc1, pc2 = vectors
        k1, k2 = ks
        result = directional_curvature(
            np.array([0.0, 0.0, 0.0]),
            k1=k1,
            k2=k2,
            pc1_dir=pc1,
            pc2_dir=pc2,
        )
        np.testing.assert_allclose(result, 0.0, atol=DEFAULT_TOLERANCE)

    @given(
        angle=st.floats(min_value=0, max_value=2 * np.pi),
        ks=curvature_values(),
        vectors=orthonormal_vectors(),
    )
    def test_euler_formula(self, angle, ks, vectors):
        pc1, pc2 = vectors
        k1, k2 = ks
        # Create a vector in the same plane as pc1 and pc2.
        direction = pc1 * np.cos(angle) + pc2 * np.sin(angle)
        result = directional_curvature(
            direction, k1=k1, k2=k2, pc1_dir=pc1, pc2_dir=pc2
        )
        expected = k1 * np.cos(angle) ** 2 + k2 * np.sin(angle) ** 2
        tol = max(
            DEFAULT_TOLERANCE * abs(k1),
            DEFAULT_TOLERANCE * abs(k2),
            DEFAULT_TOLERANCE,
        )
        np.testing.assert_allclose(result, expected, atol=tol, rtol=DEFAULT_TOLERANCE)

    @given(vectors=orthonormal_vectors())
    def test_out_of_plane_movement_raises(self, vectors):
        pc1, pc2 = vectors
        movement_direction = np.cross(pc1, pc2)
        with pytest.raises(ValueError, match="must lie in the plane"):
            directional_curvature(
                movement_direction=movement_direction,
                k1=Mock(),
                k2=Mock(),
                pc1_dir=pc1,
                pc2_dir=pc2,
            )

    @given(vectors=orthonormal_vectors())
    def test_pcs_not_unit_vectors_raises(self, vectors):
        pc1, pc2 = vectors
        scaled_pc1 = pc1 * 2.0
        with pytest.raises(ValueError, match="must be unit vectors"):
            directional_curvature(
                movement_direction=Mock(),
                k1=Mock(),
                k2=Mock(),
                pc1_dir=scaled_pc1,
                pc2_dir=pc2,
            )

        scaled_pc2 = pc2 * 2.0
        with pytest.raises(ValueError, match="must be unit vectors"):
            directional_curvature(
                movement_direction=Mock(),
                k1=Mock(),
                k2=Mock(),
                pc1_dir=pc1,
                pc2_dir=scaled_pc2,
            )


class PointPairFeaturesTest(unittest.TestCase):
    def test_returns_expected_distance_followed_by_three_angles_in_order(self) -> None:
        actual = point_pair_features(
            np.array([0.0, 0.0, 0.0]),
            np.array([3.0, 4.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
        )

        expected = [5.0, np.arccos(3 / 5), np.arccos(4 / 5), np.pi / 2]

        self.assertIsInstance(actual, np.ndarray)
        self.assertEqual(actual.shape, (4,))
        np.testing.assert_allclose(actual, expected, atol=DEFAULT_TOLERANCE, rtol=0)

    def test_coincident_points_return_zero_distance_and_zero_displacement_angles(
        self,
    ) -> None:
        position = np.array([1.0, 2.0, 3.0])

        actual = point_pair_features(
            position,
            position,
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
        )

        np.testing.assert_allclose(
            actual,
            [0.0, 0.0, 0.0, np.pi / 2],
            atol=DEFAULT_TOLERANCE,
            rtol=0,
        )


NORMAL_TOLERANCE = np.radians(1.0)


@dataclass
class Patch:
    center_index: int
    depth_noise: float
    patch: npt.NDArray[np.float64]
    patch_width: int
    pixel_spacing: float
    rotation: Rotation


@st.composite
def flat_patch(draw: st.DrawFn) -> Patch:
    """Generate a square sensor patch whose points all lie on one plane.

    The patch is a grid on the plane z = 0, rotated by `rotation`, so the plane's
    normal is `rotation.apply([0, 0, 1])`.

    Args:
        draw: The Hypothesis draw function.

    Returns:
        The patch and the values it was generated from. Its point cloud has shape
        (patch_width**2, 4) in row-major pixel order. Columns are x, y, z and a
        semantic ID, which is 1 (on object) for every point.
    """
    rot = draw(rotation())
    patch_width = draw(st.integers(min_value=16, max_value=64))
    pixel_spacing = draw(st.floats(min_value=1e-5, max_value=1e-2))
    depth_noise_factor = draw(st.floats(min_value=0.01, max_value=0.05))
    offsets = (np.arange(patch_width) - patch_width // 2) * pixel_spacing
    x, y = np.meshgrid(offsets, offsets)
    locations = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    return Patch(
        center_index=patch_width * (patch_width // 2) + patch_width // 2,
        depth_noise=depth_noise_factor * pixel_spacing,
        patch=np.column_stack([rot.apply(locations), np.ones(x.size)]),
        patch_width=patch_width,
        pixel_spacing=pixel_spacing,
        rotation=rot,
    )


class SurfaceNormalTotalLeastSquaresTest(unittest.TestCase):
    @given(
        generated_patch=flat_patch(),
        sensor_side=st.sampled_from([1.0, -1.0]),
        noise_seed=st.integers(min_value=0, max_value=2**32 - 1),
    )
    def test_noisy_flat_patch_returns_plane_normal_facing_the_sensor(
        self,
        generated_patch: Patch,
        sensor_side: float,
        noise_seed: int,
    ) -> None:
        patch = generated_patch.patch
        rng = np.random.default_rng(noise_seed)
        patch[:, :3] += rng.normal(
            scale=generated_patch.depth_noise, size=(generated_patch.patch_width**2, 3)
        )
        direction_to_sensor = sensor_side * generated_patch.rotation.apply(
            [0.0, 0.0, 1.0]
        )

        surface_normal = surface_normal_total_least_squares(
            patch, generated_patch.center_index, direction_to_sensor
        )

        assert surface_normal is not None
        assert get_angle_between(surface_normal, direction_to_sensor) < NORMAL_TOLERANCE

    @given(generated_patch=flat_patch())
    def test_noise_free_flat_patch_returns_plane_normal(
        self, generated_patch: Patch
    ) -> None:
        plane_normal = generated_patch.rotation.apply([0.0, 0.0, 1.0])

        surface_normal = surface_normal_total_least_squares(
            generated_patch.patch, generated_patch.center_index, plane_normal
        )

        assert surface_normal is not None
        np.testing.assert_allclose(
            surface_normal, plane_normal, atol=DEFAULT_TOLERANCE, rtol=0
        )

    @given(generated_patch=flat_patch())
    def test_patch_center_off_object_has_no_valid_surface_normal(
        self, generated_patch: Patch
    ) -> None:
        patch = generated_patch.patch
        patch[generated_patch.center_index, 3] = 0

        surface_normal = surface_normal_total_least_squares(
            patch,
            generated_patch.center_index,
            generated_patch.rotation.apply([0.0, 0.0, 1.0]),
        )

        assert surface_normal is None

    @given(generated_patch=flat_patch())
    def test_single_on_object_point_has_no_valid_surface_normal(
        self, generated_patch: Patch
    ) -> None:
        patch = keep_on_object(generated_patch.patch, [generated_patch.center_index])

        surface_normal = surface_normal_total_least_squares(
            patch,
            generated_patch.center_index,
            generated_patch.rotation.apply([0.0, 0.0, 1.0]),
        )

        assert surface_normal is None

    @given(generated_patch=flat_patch())
    def test_two_on_object_points_have_no_valid_surface_normal(
        self, generated_patch: Patch
    ) -> None:
        patch = keep_on_object(
            generated_patch.patch,
            [generated_patch.center_index, generated_patch.center_index + 1],
        )

        surface_normal = surface_normal_total_least_squares(
            patch,
            generated_patch.center_index,
            generated_patch.rotation.apply([0.0, 0.0, 1.0]),
        )

        assert surface_normal is None

    @given(generated_patch=flat_patch())
    def test_collinear_on_object_points_have_no_valid_surface_normal(
        self, generated_patch: Patch
    ) -> None:
        center_row = [generated_patch.center_index + offset for offset in range(-4, 5)]
        patch = keep_on_object(generated_patch.patch, center_row)

        surface_normal = surface_normal_total_least_squares(
            patch,
            generated_patch.center_index,
            generated_patch.rotation.apply([0.0, 0.0, 1.0]),
        )

        assert surface_normal is None

    @given(generated_patch=flat_patch())
    def test_noisy_center_pixel_at_object_edge_does_not_tilt_normal(
        self, generated_patch: Patch
    ) -> None:
        plane_normal = generated_patch.rotation.apply([0.0, 0.0, 1.0])
        left_half = [
            index
            for index in range(generated_patch.patch_width**2)
            if index % generated_patch.patch_width <= generated_patch.patch_width // 2
        ]
        patch = keep_on_object(generated_patch.patch, left_half)
        patch[generated_patch.center_index, :3] += (
            0.5 * generated_patch.pixel_spacing * plane_normal
        )

        surface_normal = surface_normal_total_least_squares(
            patch, generated_patch.center_index, plane_normal
        )

        assert surface_normal is not None
        assert get_angle_between(surface_normal, plane_normal) < NORMAL_TOLERANCE


def angle_between_axes(
    axis_1: npt.NDArray[np.float64], axis_2: npt.NDArray[np.float64]
) -> float:
    """Return the angle between two directions, ignoring their signs.

    A surface bends the same way along a direction and its opposite, so a principal
    direction can come out with either sign. `get_angle_between` would report 180
    degrees for a correct direction with the opposite sign.
    """
    angle = float(get_angle_between(axis_1, axis_2))
    return min(angle, np.pi - angle)


# Largest accepted angle between a principal direction and the true one, for an exact
# patch and its true surface normal.
PRINCIPAL_DIRECTION_TOLERANCE = np.radians(0.01)

# Largest accepted curvature error with a tilted surface normal, as a fraction of the
# larger true curvature.
TILTED_CURVATURE_TOLERANCE = 0.01

# Largest accepted curvature error with noise, as a fraction of 1 / half_width. The
# generated curvatures differ by 0.02 to 0.1 of 1 / half_width.
NOISY_CURVATURE_TOLERANCE = 0.01


class PrincipalCurvaturesTest(unittest.TestCase):
    @given(generated_patch=curved_patch())
    def test_true_normal_returns_curvatures_and_directions(
        self, generated_patch: CurvedPatch
    ) -> None:
        curvatures = principal_curvatures(
            generated_patch.patch,
            generated_patch.center_index,
            generated_patch.surface_normal,
        )

        assert curvatures is not None
        np.testing.assert_allclose(
            np.array([curvatures.pc1_curvature, curvatures.pc2_curvature])
            * generated_patch.half_width,
            np.array([generated_patch.pc1_curvature, generated_patch.pc2_curvature])
            * generated_patch.half_width,
            atol=DEFAULT_TOLERANCE,
            rtol=0,
        )
        assert (
            angle_between_axes(curvatures.pc1_direction, generated_patch.pc1_direction)
            < PRINCIPAL_DIRECTION_TOLERANCE
        )
        assert (
            angle_between_axes(curvatures.pc2_direction, generated_patch.pc2_direction)
            < PRINCIPAL_DIRECTION_TOLERANCE
        )

    @given(generated_patch=curved_patch(), weighted=st.booleans())
    def test_tilted_normal_and_directions_form_right_handed_orthonormal_frame(
        self, generated_patch: CurvedPatch, weighted: bool
    ) -> None:
        curvatures = principal_curvatures(
            generated_patch.patch,
            generated_patch.center_index,
            generated_patch.tilted_normal,
            weighted=weighted,
        )

        assert curvatures is not None
        frame = np.vstack(
            [
                generated_patch.tilted_normal,
                curvatures.pc1_direction,
                curvatures.pc2_direction,
            ]
        )
        np.testing.assert_allclose(
            frame @ frame.T, np.eye(3), atol=DEFAULT_TOLERANCE, rtol=0
        )
        np.testing.assert_allclose(
            np.linalg.det(frame), 1.0, atol=DEFAULT_TOLERANCE, rtol=0
        )

    @given(generated_patch=curved_patch())
    def test_tilted_normal_does_not_change_curvatures(
        self, generated_patch: CurvedPatch
    ) -> None:
        curvatures = principal_curvatures(
            generated_patch.patch,
            generated_patch.center_index,
            generated_patch.tilted_normal,
        )

        assert curvatures is not None
        largest = max(
            abs(generated_patch.pc1_curvature), abs(generated_patch.pc2_curvature)
        )
        np.testing.assert_allclose(
            [curvatures.pc1_curvature, curvatures.pc2_curvature],
            [generated_patch.pc1_curvature, generated_patch.pc2_curvature],
            atol=TILTED_CURVATURE_TOLERANCE * largest,
            rtol=0,
        )

    @given(generated_patch=curved_patch(min_curvature_gap=0.0, max_curvature_gap=0.0))
    def test_umbilical_patch_has_equal_curvatures_and_orthonormal_frame(
        self, generated_patch: CurvedPatch
    ) -> None:
        curvatures = principal_curvatures(
            generated_patch.patch,
            generated_patch.center_index,
            generated_patch.surface_normal,
        )

        assert curvatures is not None
        np.testing.assert_allclose(
            np.array([curvatures.pc1_curvature, curvatures.pc2_curvature])
            * generated_patch.half_width,
            generated_patch.pc1_curvature * generated_patch.half_width,
            atol=DEFAULT_TOLERANCE,
            rtol=0,
        )
        frame = np.vstack(
            [
                generated_patch.surface_normal,
                curvatures.pc1_direction,
                curvatures.pc2_direction,
            ]
        )
        np.testing.assert_allclose(
            frame @ frame.T, np.eye(3), atol=DEFAULT_TOLERANCE, rtol=0
        )

    @given(generated_patch=curved_patch())
    def test_patch_center_off_object_has_no_valid_principal_curvatures(
        self, generated_patch: CurvedPatch
    ) -> None:
        patch = generated_patch.patch
        patch[generated_patch.center_index, 3] = 0

        curvatures = principal_curvatures(
            patch, generated_patch.center_index, generated_patch.surface_normal
        )

        assert curvatures is None

    @given(generated_patch=curved_patch())
    def test_single_on_object_point_has_no_valid_principal_curvatures(
        self, generated_patch: CurvedPatch
    ) -> None:
        patch = keep_on_object(generated_patch.patch, [generated_patch.center_index])

        curvatures = principal_curvatures(
            patch, generated_patch.center_index, generated_patch.surface_normal
        )

        assert curvatures is None

    @given(generated_patch=curved_patch())
    def test_five_on_object_points_have_no_valid_principal_curvatures(
        self, generated_patch: CurvedPatch
    ) -> None:
        center = generated_patch.center_index
        width = generated_patch.patch_width
        patch = keep_on_object(
            generated_patch.patch,
            [center, center - 1, center + 1, center - width, center + width],
        )

        curvatures = principal_curvatures(patch, center, generated_patch.surface_normal)

        assert curvatures is None

    @given(
        generated_patch=curved_patch(),
        n_lines=st.integers(min_value=1, max_value=2),
        is_row=st.booleans(),
    )
    def test_points_on_one_or_two_lines_have_no_valid_principal_curvatures(
        self, generated_patch: CurvedPatch, n_lines: int, is_row: bool
    ) -> None:
        width = generated_patch.patch_width
        pixels = np.arange(width**2).reshape(width, width)
        lines = slice(width // 2, width // 2 + n_lines)
        on_object = pixels[lines] if is_row else pixels[:, lines]
        patch = keep_on_object(generated_patch.patch, on_object.ravel().tolist())

        curvatures = principal_curvatures(
            patch, generated_patch.center_index, generated_patch.surface_normal
        )

        assert curvatures is None

    @given(
        generated_patch=curved_patch(),
        noise_factor=st.floats(min_value=0.01, max_value=0.05),
        noise_seed=st.integers(min_value=0, max_value=2**32 - 1),
    )
    def test_depth_noise_barely_changes_curvatures_and_keeps_frame_orthonormal(
        self, generated_patch: CurvedPatch, noise_factor: float, noise_seed: int
    ) -> None:
        patch = generated_patch.patch
        pixel_spacing = generated_patch.half_width / (generated_patch.patch_width // 2)
        depth_noise = np.random.default_rng(noise_seed).normal(
            scale=noise_factor * pixel_spacing, size=len(patch)
        )
        patch[:, :3] += np.outer(depth_noise, generated_patch.surface_normal)

        curvatures = principal_curvatures(
            patch, generated_patch.center_index, generated_patch.surface_normal
        )

        assert curvatures is not None
        np.testing.assert_allclose(
            [curvatures.pc1_curvature, curvatures.pc2_curvature],
            [generated_patch.pc1_curvature, generated_patch.pc2_curvature],
            atol=NOISY_CURVATURE_TOLERANCE / generated_patch.half_width,
            rtol=0,
        )
        frame = np.vstack(
            [
                generated_patch.surface_normal,
                curvatures.pc1_direction,
                curvatures.pc2_direction,
            ]
        )
        np.testing.assert_allclose(
            frame @ frame.T, np.eye(3), atol=DEFAULT_TOLERANCE, rtol=0
        )

    @given(
        generated_patch=curved_patch(),
        lift_factor=st.floats(min_value=0.25, max_value=1.0),
    )
    def test_noisy_center_pixel_barely_changes_curvatures(
        self, generated_patch: CurvedPatch, lift_factor: float
    ) -> None:
        patch = generated_patch.patch
        pixel_spacing = generated_patch.half_width / (generated_patch.patch_width // 2)
        patch[generated_patch.center_index, :3] += (
            lift_factor * pixel_spacing * generated_patch.surface_normal
        )

        curvatures = principal_curvatures(
            patch, generated_patch.center_index, generated_patch.surface_normal
        )

        assert curvatures is not None
        np.testing.assert_allclose(
            [curvatures.pc1_curvature, curvatures.pc2_curvature],
            [generated_patch.pc1_curvature, generated_patch.pc2_curvature],
            atol=NOISY_CURVATURE_TOLERANCE / generated_patch.half_width,
            rtol=0,
        )
