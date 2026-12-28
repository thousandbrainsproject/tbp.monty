# Copyright 2025-2026 Thousand Brains Project
# Copyright 2023-2024 Numenta Inc.
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import scipy.linalg
from numpy.typing import ArrayLike

from tbp.monty.frameworks.utils.spatial_arithmetics import (
    TangentFrame,
    get_angle_between,
    get_right_hand_angle,
    non_singular_mat,
    normalize,
)
from tbp.monty.geometry import SurfacePoseVectors

logger = logging.getLogger(__name__)

FLAT_THRESHOLD = 0.001

MIN_RELATIVE_EIGENVALUE_GAP = 1e-6
MIN_RELATIVE_EIGENVALUE = 1e-12


def arc_from_projection(
    tangent_projection: float,
    curvature: float,
    threshold: float = FLAT_THRESHOLD,
) -> float:
    """Correct displacement to true arc length on a curved surface.

    When a sensor moves along a curved surface, the straight-line displacement
    measured in the tangent plane underestimates the true distance traveled
    along the curve. This function corrects that by converting the displacement
    projection back to the actual arc length.

    The correction assumes that the surface is locally a circle. This approximation
    holds well when curvature is approximately constant over the displacement,
    but is inaccurate for surfaces with rapidly varying curvature.

    The relationship between arc length and its tangent-plane projection on a
    circle of curvature k is:

        tangent_projection = sin(k * arc_length) / k
        arc_length        = arcsin(k * tangent_projection) / k

    Reference:
        Do Carmo, M.P. "Differential Geometry of Curves and Surfaces",
        2nd ed., Dover, 2016, Section 3-2.

    Note:
        The formula works for both convex and concave surfaces because the
        arc-to-projection geometry on a circle is the same regardless of the sign
        of curvature.

    Args:
        tangent_projection: Signed displacement component projected onto a
            tangent-plane basis direction.
        curvature: Normal curvature along the basis direction (from Euler's
            formula). May be negative (convex) or positive (concave).
        threshold: Skip correction when |k * p| < threshold (the flat
            approximation is already accurate).

    Returns:
        Estimated signed arc length. Returns tangent_projection unchanged if
        |k * p| < threshold (arc-chord difference is negligible) or
        |k * p| >= 1.0 (arcsin domain guard).
    """
    abs_k = abs(curvature)
    abs_p = abs(tangent_projection)
    kp = abs_k * abs_p

    if kp < threshold:
        # When |k * p| < 0.001, the difference in arcsin(k*p) and k*p
        # is negligible and no arc-length correction is needed
        return tangent_projection

    if kp >= 1.0:
        # |k * p| >= 1.0 means the chord length p is greater than the radius of
        # curvature, i.e. we move beyond the most extreme visible point of the surface,
        # assuming uniform curvature. Either we are on a different surface, or the
        # curvature is not uniform (the surface curves back), and the system will
        # underestimate 2D distance traveled. The higher-level solution is a policy
        # that takes smaller steps in 3D space to better estimate movements in 2D space.
        logger.warning(
            "Arc correction skipped: |k*p| = %.4f >= 1.0 "
            "(tangent_projection=%.6f, curvature=%.6f)",
            kp,
            tangent_projection,
            curvature,
        )
        return tangent_projection

    arc_length = np.arcsin(kp) / abs_k
    return float(np.copysign(arc_length, tangent_projection))


def is_unit_vector(vector: ArrayLike, tolerance: float = 1e-6) -> bool:
    return np.allclose(np.linalg.norm(vector), 1.0, atol=tolerance)


def is_coplanar(
    basis_1: ArrayLike, basis_2: ArrayLike, vector: ArrayLike, tolerance: float = 1e-6
) -> bool:
    plane_normal = np.cross(basis_1, basis_2)
    out_of_plane_magnitude = abs(np.dot(vector, plane_normal))
    return np.allclose(out_of_plane_magnitude, 0.0, atol=tolerance)


def directional_curvature(
    movement_direction: ArrayLike,
    k1: float,
    k2: float,
    pc1_dir: np.ndarray,
    pc2_dir: np.ndarray,
) -> float:
    """Compute normal curvature in a given direction via Euler's curvature formula.

    Returns the scalar normal curvature of the surface along `movement_direction`,
    given the two principal curvatures and their directions.

    k(theta) = k1 * cos^2(theta) + k2 * sin^2(theta)

    where theta is the angle between `movement_direction` and `pc1_dir`.

    This formula is only valid when `pc1_dir` and `pc2_dir` are the principal
    curvature directions and not for arbitrary orthonormal vectors.

    Reference: Weisstein, Eric W. "Euler Curvature Formula." MathWorld.
    https://mathworld.wolfram.com/EulerCurvatureFormula.html

    Args:
        movement_direction: Direction vector (will be normalized).
        k1: First principal curvature (corresponds to pc1_dir).
        k2: Second principal curvature (corresponds to pc2_dir).
        pc1_dir: First principal curvature direction (unit vector in tangent plane).
        pc2_dir: Second principal curvature direction (unit vector in tangent plane).

    Returns:
        Normal curvature in the given direction.

    Raises:
        ValueError: If pc1_dir and pc2_dir are not unit vectors, or if
            movement_direction does not lie in the plane spanned by pc1_dir
            and pc2_dir.
    """
    if not (is_unit_vector(pc1_dir) and is_unit_vector(pc2_dir)):
        raise ValueError("The pc1_dir and pc2_dir must be unit vectors.")

    if np.allclose(np.linalg.norm(movement_direction), 0.0):
        return 0.0

    move_hat = normalize(movement_direction)

    if not is_coplanar(pc1_dir, pc2_dir, move_hat):
        raise ValueError(
            "The movement_direction must lie in the plane of pc1_dir and pc2_dir."
        )

    cos_theta_squared = np.dot(move_hat, pc1_dir) ** 2
    sin_theta_squared = 1.0 - cos_theta_squared
    return k1 * cos_theta_squared + k2 * sin_theta_squared


def arc_length_corrected_displacement(
    du: float,
    dv: float,
    basis_u: np.ndarray,
    basis_v: np.ndarray,
    principal_curvatures: np.ndarray,
    curvature_pose_vectors: SurfacePoseVectors,
) -> tuple[float, float]:
    """Convert chord-length displacements to arc-length along each basis axis.

    Uses Euler's formula to find the normal curvature in each basis direction,
    then corrects the flat-plane displacement to the corresponding arc length.

    Args:
        du: Displacement along basis_u (chord length).
        dv: Displacement along basis_v (chord length).
        basis_u: First tangent-frame basis vector.
        basis_v: Second tangent-frame basis vector.
        principal_curvatures: Array [k1, k2] of principal curvature magnitudes.
        curvature_pose_vectors: surface pose vectors with principal curvatures.

    Returns:
        (arc_u, arc_v): Arc-length-corrected displacements.
    """
    k_u = directional_curvature(
        basis_u,
        principal_curvatures[0],
        principal_curvatures[1],
        curvature_pose_vectors.principal_curvature_1,
        curvature_pose_vectors.principal_curvature_2,
    )
    k_v = directional_curvature(
        basis_v,
        principal_curvatures[0],
        principal_curvatures[1],
        curvature_pose_vectors.principal_curvature_1,
        curvature_pose_vectors.principal_curvature_2,
    )
    return (
        arc_from_projection(du, k_u),
        arc_from_projection(dv, k_v),
    )


def surface_normal_naive(point_cloud, patch_radius_frac=2.5):
    """Estimate surface normal.

    This is a very simplified alternative to open3d's estimate_normals where we
    make use of several assumptions specific to our case:
    - we know which locations are neighboring locations from the camera patch
      arrangement
    - we only need the surface normal at the center of the patch

    TODO: Calculate surface normal from multiple points at different distances (tan_len
          values) and then take the average of them. Test if this improves robustness
          to raw sensor noise.

    Args:
        point_cloud: List of 3D coordinates with flags indicating whether each
            point lies on the object. Shape = [n, 4].
        patch_radius_frac: Fraction of observation size to use for SN calculation.
            Default of 2.5 means that we look half_obs_dim//2.5 to the left, right, up
            and down. With a resolution of 64x64 that would be 12 pixels. The
            calculated tan_len (in this example 12) describes the distance of pixels
            used to span up the two tangent vectors to calculate the surface normals.
            These two vectors are then used to calculate the surface normal by taking
            the cross product. If we set tan_len to a larger value, the surface normal
            is more influenced by the global shape of the patch.

    Returns:
        norm: Estimated surface normal at the center of the patch.
        valid_sn: Boolean indicating whether the surface normal was valid (True by
            default); an invalid surface normal means there were not enough points in
            the patch to make any estimate of the surface normal.
    """
    obs_dim = int(np.sqrt(point_cloud.shape[0]))
    half_obs_dim = obs_dim // 2
    center_id = half_obs_dim + obs_dim * half_obs_dim
    assert patch_radius_frac > 1, "patch_radius_frac needs to be > 1"
    tan_len = int(half_obs_dim // patch_radius_frac)
    found_surface_normal = False
    valid_sn = True
    while not found_surface_normal:
        center_id_up = half_obs_dim + obs_dim * (half_obs_dim - tan_len)
        center_id_down = half_obs_dim + obs_dim * (half_obs_dim + tan_len)

        vecup = point_cloud[center_id_up, :3] - point_cloud[center_id, :3]
        vecdown = point_cloud[center_id_down, :3] - point_cloud[center_id, :3]
        vecright = point_cloud[center_id + tan_len, :3] - point_cloud[center_id, :3]
        vecleft = point_cloud[center_id - tan_len, :3] - point_cloud[center_id, :3]

        vecup_norm = normalize(vecup)
        vecdown_norm = normalize(vecdown)
        vecright_norm = normalize(vecright)
        vecleft_norm = normalize(vecleft)

        # Check if tan_len up and right land on the object and calculate the
        # surface normal from those
        norm1, norm2 = None, None
        if (point_cloud[center_id_up, 3] > 0) and (
            point_cloud[center_id + tan_len, 3] > 0
        ):
            norm1 = -np.cross(vecup_norm, vecright_norm)
        # Check if tan_len down and left land on the object and calculate the
        # surface normal from those
        if (point_cloud[center_id_down, 3] > 0) and (
            point_cloud[center_id - tan_len, 3] > 0
        ):
            norm2 = -np.cross(vecdown_norm, vecleft_norm)

        # If any of the surrounding points were not on the object only use one sn.
        if norm1 is None:
            norm1 = norm2
        if norm2 is None:
            norm2 = norm1
        if norm1 is None and norm2 is None:
            # Try the opposite
            if (point_cloud[center_id_up, 3] > 0) and (
                point_cloud[center_id - tan_len, 3] > 0
            ):
                norm1 = np.cross(vecup_norm, vecleft_norm)

            # Check if tan_len down and left land on the object and calculate
            # the surface normal from those

            if (point_cloud[center_id_down, 3] > 0) and (
                point_cloud[center_id + tan_len, 3] > 0
            ):
                norm2 = np.cross(vecdown_norm, vecright_norm)
            if norm1 is None:
                norm1 = norm2
            if norm2 is None:
                norm2 = norm1
        if norm1 is not None:
            found_surface_normal = True
        else:
            # If none of the combinations worked, 3/4 of the points are off the object,
            # So try a smaller tan_len
            tan_len = tan_len // 2
            if tan_len < 1:
                norm1 = norm2 = np.array([0.0, 0.0, 1.0])
                valid_sn = False
                found_surface_normal = True
    norm = np.mean([norm1, norm2], axis=0)
    # Norm = np.cross(vec1_norm, vec2_norm)
    norm = normalize(norm)

    return norm, valid_sn


def surface_normal_ordinary_least_squares(
    sensor_frame_data, cam_to_world, center_id, neighbor_patch_frac=3.2
):
    """Extracts the surface normal direction from a noisy point cloud.

    Uses ordinary least-squares fitting with error minimization along the view
    direction.

    Args:
        sensor_frame_data: Point cloud in sensor coordinates (assumes the full
            patch is provided, i.e., no preliminary filtering of off-object points).
        cam_to_world: Matrix defining the sensor-to-world frame transformation.
        center_id: ID of the center point in the point cloud.
        neighbor_patch_frac: Fraction of the patch width that defines the
            local neighborhood within which to perform the least-squares fitting.

    Returns:
        surface_normal: Estimated surface normal at the center of the patch.
        valid_sn: Boolean indicating whether the surface normal was valid; defaults
            to True. An invalid surface normal means there were not enough points in
            the patch to make any estimate of the surface normal.
    """
    # Make sure that patch center is on the object
    if sensor_frame_data[center_id, 3] > 0:
        # Define local neighborhood for least-squares fitting
        # Only use neighbors that lie on an object to extract surface normals
        center = sensor_frame_data[center_id, :3]
        neighbors_on_obj = on_object_points_near_center(
            sensor_frame_data, center_id, neighbor_patch_frac
        )
        neighbor_offsets = neighbors_on_obj - center

        # Solve linear least-square regression: X^{T}X w = X^{T}y <==> Aw = b
        x_mat = neighbor_offsets.copy()
        x_mat[:, 2] = np.ones((neighbor_offsets.shape[0],))
        y = neighbor_offsets[:, 2]
        a_mat = np.matmul(x_mat.T, x_mat)
        b = np.matmul(x_mat.T, y)

        valid_sn = True
        if non_singular_mat(a_mat):
            w = np.linalg.solve(a_mat, b)

            # Compute surface normal from fitted weights and normalize it
            surface_normal = np.ones((3,))
            surface_normal[:2] = -w[:2].copy()
            surface_normal = normalize(surface_normal)

            # Make sure surface normal points upwards
            if surface_normal[2] < 0:
                surface_normal *= -1

            # Express surface normal back to world coordinate frame
            surface_normal = np.matmul(cam_to_world[:3, :3], surface_normal)

        else:  # Not enough point to compute
            surface_normal = np.array([0.0, 0.0, 1.0])
            valid_sn = False
            logger.debug("Warning : Singular matrix encountered in get_surface_normal!")

    # Patch center does not lie on an object
    else:
        surface_normal = np.array([0.0, 0.0, 1.0])
        valid_sn = False
        logger.debug("Warning : Patch center does not lie on an object!")

    return surface_normal, valid_sn


def _is_degenerate_patch(eigenvalues: npt.NDArray[np.float64]) -> bool:
    """Tell whether a patch has no unique best-fit plane.

    The surface normal is the direction of least spread of the patch's points. It
    is unique only when the smallest eigenvalue of their covariance is separated
    from the middle one. Fewer than three points, or points on one line, have no
    such separation.

    Args:
        eigenvalues: The three eigenvalues of the points' covariance matrix, in
            ascending order.

    Returns:
        True if the gap between the two smallest eigenvalues, relative to the
        largest, is at most MIN_RELATIVE_EIGENVALUE_GAP, or if the points have
        no spread at all.
    """
    smallest, middle, largest = eigenvalues
    if largest <= 0:
        return True
    relative_gap = (middle - smallest) / largest
    return bool(relative_gap <= MIN_RELATIVE_EIGENVALUE_GAP)


def surface_normal_total_least_squares(
    point_cloud: npt.NDArray[np.float64],
    center_index: int,
    direction_to_sensor: npt.NDArray[np.float64],
    neighbor_patch_frac: float = 3.2,
) -> npt.NDArray[np.float64] | None:
    """Estimate the surface normal at the center of a sensor patch.

    Fits a plane to the on-object points near the patch center by total least
    squares: the plane passes through the points' centroid, and its normal is the
    direction in which the points spread the least, i.e. the eigenvector of their
    covariance matrix with the smallest eigenvalue. `np.linalg.eigh` sorts the
    eigenvalues in ascending order, so that is the first eigenvector.

    Args:
        point_cloud: Points of the full square patch in world coordinates and
            row-major pixel order, with shape (n_points, 4). Columns are x, y, z
            and a semantic ID that is positive for points on an object.
        center_index: Index of the patch's center point in the point cloud.
        direction_to_sensor: Direction from the surface to the sensor. The
            returned surface normal is flipped to face it.
        neighbor_patch_frac: The points used for the fit lie within a pixel radius
            of the center equal to the patch width divided by this value.

    Returns:
        Unit surface normal facing the sensor, or None if the patch does not
        determine a unique one: the patch center is off the object or the patch is
        degenerate (see `_is_degenerate_patch`).
    """
    is_center_on_object = point_cloud[center_index, 3] > 0
    if not is_center_on_object:
        logger.debug("Patch center is off the object: no valid surface normal.")
        return None

    neighbors = on_object_points_near_center(
        point_cloud, center_index, neighbor_patch_frac
    )
    covariance = np.cov(neighbors, rowvar=False, bias=True)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if _is_degenerate_patch(eigenvalues):
        logger.debug("Degenerate patch: no valid surface normal.")
        return None

    surface_normal = eigenvectors[:, 0]
    # An eigenvector's sign is arbitrary; pick the one facing the sensor, which is
    # the side of the surface the sensor sees.
    if np.dot(surface_normal, direction_to_sensor) < 0:
        surface_normal = -surface_normal
    return surface_normal


# Old implementation for principal curvature extraction; refer to the
# Review the get_principal_curvatures() function for the new implementation.
def curvature_at_point(point_cloud, center_id, normal):
    """Compute principal curvatures from a point cloud.

    Computes the two principal curvatures of a 2D surface and the corresponding
    principal directions.

    Args:
        point_cloud: Point cloud (2D numpy array) on which the local surface is
            approximated.
        center_id: Center point around which the local curvature is estimated.
        normal: Surface normal at the center point.

    Returns:
        k1: First principal curvature.
        k2: Second principal curvature.
        dir1: First principal direction.
        dir2: Second principal direction.
    """
    if point_cloud[center_id, 3] > 0:
        on_obj = point_cloud[:, 3] > 0
        adjusted_center_id = sum(on_obj[:center_id])
        point_cloud = point_cloud[on_obj, :3]
        # Step 1) project point coordinates onto local reference frame computed based
        # On the normal:

        # Get local reference frame (ev,fv,nv) at x:
        nv = normalize(normal)  # In case normal is not normalized

        # Find two directions ev and fv orthogonal to nv:
        e = np.zeros(3)

        if abs(nv[0]) < 0.5:
            e[0] = 1
        elif abs(nv[1]) < 0.5:
            e[1] = 1
        else:
            e[2] = 1

        f = np.cross(nv, e)
        fv = normalize(f)
        ev = np.cross(fv, nv)

        x = point_cloud[adjusted_center_id]
        dx = point_cloud - x  # Our point x is the origin of the local reference frame

        # Compute projections:
        u = np.dot(dx, ev)
        v = np.dot(dx, fv)
        w = np.dot(dx, nv)

        # Step 2) do least-squares fit to get the parameters of the quadratic form
        # Quadratic form: w=a*u*u+b*v*v+c*u*v+d*u+e*v:
        data = np.zeros((len(point_cloud), 5))

        data[:, 0] = np.multiply(u, u)
        data[:, 1] = np.multiply(v, v)
        data[:, 2] = np.multiply(u, v)
        data[:, 3] = u
        data[:, 4] = v

        beta = np.dot(np.transpose(data), w)
        a = np.dot(np.transpose(data), data)

        # Rarely, "a" can be singular, causing numpy to throw an error.
        # This appears to be caused by the surface-agent gathering observations that
        # are largely off the object, but not entirely (e.g. <25% visible), resulting
        # in a system with insufficient data to be solvable.
        if non_singular_mat(a):
            params = np.linalg.solve(a, beta)

            # Step 3) compute 1st and 2nd fundamental forms guv and buv:
            guv = np.zeros((2, 2))
            guv[0, 0] = 1 + params[3] * params[3]
            guv[0, 1] = params[3] * params[4]
            guv[1, 0] = guv[0, 1]
            guv[1, 1] = 1 + params[4] * params[4]

            buv = np.zeros((2, 2))
            buv[0, 0] = 2 * params[0]
            buv[0, 1] = params[2]
            buv[1, 0] = buv[0, 1]
            buv[1, 1] = 2 * params[1]

            # Step 4) compute the principle curvatures and directions:
            # TODO: here convex PCs are negative but I think they should be positive
            m = np.linalg.inv(guv).dot(buv)
            eigval, eigvec = np.linalg.eig(m)
            idx = eigval.argsort()[::-1]
            eigval_sorted = eigval[idx]
            eigvec_sorted = eigvec[:, idx]

            k1 = eigval_sorted[0]
            k2 = eigval_sorted[1]

            # TODO: sometimes dir1 and dir2 are not orthogonal, why?
            # Principal directions in the same coordinate frame as points:
            dir1 = eigvec_sorted[0, 0] * ev + eigvec_sorted[1, 0] * fv
            dir2 = eigvec_sorted[0, 1] * ev + eigvec_sorted[1, 1] * fv
            if get_right_hand_angle(dir1, dir2, nv) < 0:
                # Always have dir2 point to the righthand side of dir1
                dir2 = -dir2

            valid_pc = True

        else:
            k1, k2, dir1, dir2 = 0, 0, [0, 0, 0], [0, 0, 0]
            valid_pc = False
            logger.debug(
                "Warning : Singular matrix encountered in get-curvature-at-point!"
            )

    else:
        k1, k2, dir1, dir2 = 0, 0, [0, 0, 0], [0, 0, 0]
        valid_pc = False

    return k1, k2, dir1, dir2, valid_pc


@dataclass
class PrincipalCurvatures:
    """Principal curvatures of a surface at a point, and their directions.

    Curvature is negative where the surface bends away from the surface normal. The
    surface normal points out of the object, so convex surfaces have negative
    curvatures and concave ones positive. PC1 is the larger signed value: on a convex
    cylinder it is the zero curvature along the axis.
    """

    pc1_curvature: float
    """Larger of the two signed curvatures, in 1/meters."""

    pc2_curvature: float
    """Smaller of the two signed curvatures, in 1/meters."""

    pc1_direction: npt.NDArray[np.float64]
    """Direction in which the surface has curvature `pc1_curvature`."""

    pc2_direction: npt.NDArray[np.float64]
    """Direction in which the surface has curvature `pc2_curvature`."""


def principal_curvatures(
    point_cloud: npt.NDArray[np.float64],
    center_index: int,
    surface_normal: npt.NDArray[np.float64],
    neighbor_patch_frac: float = 2.13,
    weighted: bool = True,
) -> PrincipalCurvatures | None:
    """Estimate the principal curvatures at the center of a sensor patch.

    Fits a quadratic surface to the on-object points by least squares. With u and v
    the coordinates in the plane perpendicular to the surface normal, measured from
    the patch center, its height along the surface normal is

        h(u, v) = h_0 + h_u * u + h_v * v
                  + h_uu * u^2 / 2 + h_uv * u * v + h_vv * v^2 / 2

    The coefficients are named after the derivatives they equal at u = v = 0: h_u and
    h_v are the slopes, and h_uu, h_uv and h_vv say how the surface bends.

    The curvatures are those of the fitted surface at u = v = 0. Its own normal there
    can differ slightly from the given surface normal, so pc1_direction is projected
    onto the plane perpendicular to the given one, and pc2_direction completes the
    frame.

    Args:
        point_cloud: Points of the full square patch in row-major pixel order, with
            shape (n_points, 4). Columns are x, y, z and a semantic ID that is
            positive for points on an object.
        center_index: Index of the patch's center point in the point cloud.
        surface_normal: Unit surface normal at the center point.
        neighbor_patch_frac: With `weighted`, the standard deviation of the Gaussian
            weights is the patch width divided by this value.
        weighted: Whether points near the center weigh more in the fit (see
            `weight_matrix`).

    Returns:
        The principal curvatures and their directions, or None if the patch does not
        determine them: the patch center is off the object, or the on-object points
        do not determine a unique surface. The surface normal, pc1_direction and
        pc2_direction form a right-handed orthonormal frame.
    """
    is_center_on_object = point_cloud[center_index, 3] > 0
    if not is_center_on_object:
        logger.debug("Patch center is off the object: no valid principal curvatures.")
        return None

    is_on_object = point_cloud[:, 3] > 0
    offsets = point_cloud[is_on_object, :3] - point_cloud[center_index, :3]
    # Largest offset from the center along any axis.
    length_scale = np.abs(offsets).max()
    if length_scale == 0:
        logger.debug("All points coincide: no valid principal curvatures.")
        return None
    # Fit in units of the length scale, so that the size of the patch does not matter.
    offsets /= length_scale

    tangent_frame = TangentFrame(surface_normal)
    tangent_u, tangent_v = tangent_frame.basis_u, tangent_frame.basis_v
    u = offsets @ tangent_u
    v = offsets @ tangent_v
    height = offsets @ surface_normal

    weights = (
        weight_matrix(point_cloud.shape[0], center_index, neighbor_patch_frac)
        if weighted
        else np.ones((point_cloud.shape[0], 1))
    )
    coefficients = _fit_quadratic_surface(u, v, height, weights[is_on_object, 0])
    if coefficients is None:
        logger.debug("Undetermined surface fit: no valid principal curvatures.")
        return None

    _, h_u, h_v, h_uu, h_uv, h_vv = coefficients
    first_form, second_form = _fundamental_forms(h_u, h_v, h_uu, h_uv, h_vv)
    # Solves second_form @ d = k * first_form @ d. Eigenvalues are in ascending order.
    # Eigenvectors are (u, v) components of directions on the fitted surface.
    eigenvalues, eigenvectors = scipy.linalg.eigh(second_form, first_form)
    pc2_curvature, pc1_curvature = eigenvalues
    pc1_u, pc1_v = eigenvectors[:, 1]

    pc1_direction = normalize(pc1_u * tangent_u + pc1_v * tangent_v)
    return PrincipalCurvatures(
        pc1_curvature=pc1_curvature / length_scale,
        pc2_curvature=pc2_curvature / length_scale,
        pc1_direction=pc1_direction,
        pc2_direction=np.cross(surface_normal, pc1_direction),
    )


def _fit_quadratic_surface(
    u: npt.NDArray[np.float64],
    v: npt.NDArray[np.float64],
    height: npt.NDArray[np.float64],
    weights: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64] | None:
    """Fit a quadratic surface to points by weighted least squares.

    The coordinates should be of order 1, since the check for undetermined
    coefficients compares terms of different degrees.

    Args:
        u: First tangent-plane coordinate of each point, with shape (n_points,).
        v: Second tangent-plane coordinate of each point.
        height: Coordinate of each point along the surface normal.
        weights: Non-negative weight of each point.

    Returns:
        Coefficients h_0, h_u, h_v, h_uu, h_uv and h_vv (see `principal_curvatures`),
        or None if the points do not determine them uniquely. That is the case when
        there are fewer than six points, or when they all lie on one conic, such as
        one or two lines.
    """
    # The constant term lets the surface miss the center point, whose own noise would
    # otherwise bend the whole fit.
    basis_values = [np.ones_like(u), u, v, u * u / 2, u * v, v * v / 2]
    terms = np.column_stack(basis_values)

    # Weighted least squares: solve (X^T W X) coefficients = X^T W height.
    weighted_terms = terms.T * weights
    normal_matrix = weighted_terms @ terms
    rank = np.linalg.matrix_rank(
        normal_matrix, rtol=MIN_RELATIVE_EIGENVALUE, hermitian=True
    )
    if rank < len(basis_values):
        return None
    return np.linalg.solve(normal_matrix, weighted_terms @ height)


def _fundamental_forms(
    h_u: float, h_v: float, h_uu: float, h_uv: float, h_vv: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the fundamental forms of a quadratic surface at u = v = 0.

    The first form measures lengths and angles on the surface, the second how the
    surface bends. The principal curvatures k and directions d solve
    second @ d = k * first @ d.

    Reference:
        Definitions: https://math.uchicago.edu/~may/REU2012/REUPapers/Chase.pdf
        Intuition: https://math.stackexchange.com/questions/757392/first-and-second-fundamental-form-intuition

    Args:
        h_u: Slope of the surface's height along u.
        h_v: Slope along v.
        h_uu: Second derivative of the height along u.
        h_uv: Mixed second derivative.
        h_vv: Second derivative along v.

    Returns:
        The first and second fundamental forms, each of shape (2, 2).
    """
    first_form = np.array([[1 + h_u**2, h_u * h_v], [h_u * h_v, 1 + h_v**2]])
    second_form = np.array([[h_uu, h_uv], [h_uv, h_vv]]) / np.sqrt(1 + h_u**2 + h_v**2)
    return first_form, second_form


def on_object_points_near_center(
    point_cloud: npt.NDArray[np.float64],
    center_index: int,
    neighbor_patch_frac: float,
) -> npt.NDArray[np.float64]:
    """Select the on-object points within a pixel radius of the patch center.

    Args:
        point_cloud: Points of a square patch in row-major pixel order, with
            shape (n_points, 4). Columns are x, y, z and a semantic ID that is
            positive for points on an object.
        center_index: Index of the patch's center point in the point cloud.
        neighbor_patch_frac: The radius, in pixels, is the patch width divided
            by this value.

    Returns:
        Locations of the selected points, with shape (n_selected, 3).
    """
    n_points = point_cloud.shape[0]
    patch_width = int(np.sqrt(n_points))
    radius = patch_width / neighbor_patch_frac

    is_near_center = (
        pixel_dist_to_center(n_points, patch_width, center_index) <= radius
    ).reshape(n_points)
    is_on_object = point_cloud[:, 3] > 0
    return point_cloud[is_near_center & is_on_object, :3]


def weight_matrix(n_points, center_id, neighbor_patch_frac=2.13):
    """Extract individual pixel weights for least-squares fitting.

    Each pixel weight is sampled from a Gaussian distribution based on its distance
    to the patch center.

    Args:
        n_points: Total number of points in the full RGB-D square patch.
        center_id: ID of the center point in the point cloud.
        neighbor_patch_frac: Fraction of the patch width that defines the standard
            deviation of the Gaussian distribution used to sample the weights.

    Returns:
        Diagonal weight matrix of shape (n_points, 1).
    """
    # Extract center and all its neighbors
    patch_width = int(np.sqrt(n_points))
    sigma = patch_width / neighbor_patch_frac

    # Compute pixel distances to patch center (in pixel space).
    dist_to_center = pixel_dist_to_center(n_points, patch_width, center_id)

    # Compute weight matrix based on those distances
    w_coefs = (
        1.0
        / (np.sqrt(2 * np.pi) * sigma)
        * np.exp(-np.square(dist_to_center) / (2 * sigma**2))
    )
    w_diag = w_coefs.reshape((n_points, 1))
    w_diag /= np.sum(w_diag)
    return w_diag


def pixel_dist_to_center(n_points, patch_width, center_id):
    """Extract the relative distance of each pixel to the patch center (in pixel space).

    Args:
        n_points: Total number of points in the patch.
        patch_width: Width of the square patch.
        center_id: ID of the patch center.

    Returns:
        Relative distance of each pixel to the patch center (in pixel space).
    """
    # Get coordinates (in pixel space) of all pixels in the patch
    point_idx = np.arange(n_points).reshape(patch_width, patch_width)
    x, y = np.meshgrid(np.arange(patch_width), np.arange(patch_width))
    pos = np.dstack((x, y))

    # Compute relative distance to patch center
    pos_center = pos[point_idx == center_id]
    return np.linalg.norm(pos - pos_center, axis=2)


def point_pair_features(
    pos_i: npt.NDArray[np.float64],
    pos_j: npt.NDArray[np.float64],
    normal_i: npt.NDArray[np.float64],
    normal_j: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Return point pair features between pairs of points.

    All inputs have shape (..., 3) and broadcast against each other, so this
    computes features for a single pair or for many pairs at once.

    Args:
        pos_i: Location of point 1.
        pos_j: Location of point 2.
        normal_i: Surface normal of point 1.
        normal_j: Surface normal of point 2.

    Returns:
        Point pair features of shape (..., 4): the distance between the points,
        followed by the angles (normal_i, pos_j - pos_i), (normal_j, pos_j - pos_i)
        and (normal_i, normal_j).
    """
    pseudo: npt.NDArray[np.float64] = pos_j - pos_i
    return np.stack(
        [
            np.linalg.norm(pseudo, axis=-1),
            get_angle_between(normal_i, pseudo),
            get_angle_between(normal_j, pseudo),
            get_angle_between(normal_i, normal_j),
        ],
        axis=-1,
    )


def scale_clip(to_scale, clip):
    """Clip values into a range and scale with the square root.

    This can be used to bring Gaussian and mean curvatures into a reasonable range
    and remove outliers, which makes it easier to handle noise.
    The sign is preserved before applying the square root.

    Args:
        to_scale: Array where each element should be scaled.
        clip: Range to which the array values should be clipped.

    Returns:
        Scaled values of the array.
    """
    to_scale = np.clip(to_scale, -clip, clip)
    negative = to_scale < 0
    scaled = np.sqrt(np.abs(to_scale))
    if len(scaled.shape) == 0:  # Just a scalar value
        if negative:
            scaled = scaled * -1
    else:  # An array
        scaled[negative] = scaled[negative] * -1
    return scaled


def log_sign(to_scale):
    """Apply symlog to the input array, preserving sign.

    This implementation ensures that the sign of the input values is preserved and
    avoids extreme outputs when values are close to 0.

    Args:
        to_scale: Array to scale.

    Returns:
        Scaled values of the array.
    """
    to_scale = np.asarray(to_scale)
    sign = np.sign(to_scale)  # Preserve sign
    abs_vals = np.abs(to_scale)
    log_vals = np.log(abs_vals + 1)  # Avoid extreme values around 0
    return sign * log_vals
