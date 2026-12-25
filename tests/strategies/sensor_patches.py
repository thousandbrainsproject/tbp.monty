# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

from dataclasses import dataclass

import hypothesis.strategies as st
import numpy as np
import numpy.typing as npt

from tests.strategies.geometry import rotation


@dataclass
class FlatPatch:
    center_index: int
    depth_noise: float
    patch: npt.NDArray[np.float64]
    patch_width: int
    pixel_spacing: float
    surface_normal: npt.NDArray[np.float64]


@st.composite
def flat_patch(draw: st.DrawFn) -> FlatPatch:
    """Generate a square sensor patch whose points all lie on one plane.

    The patch is a grid on the plane z = 0, rotated by a generated rotation. Its
    surface normal is the rotated z axis.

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
    return FlatPatch(
        center_index=patch_width * (patch_width // 2) + patch_width // 2,
        depth_noise=depth_noise_factor * pixel_spacing,
        patch=np.column_stack([rot.apply(locations), np.ones(x.size)]),
        patch_width=patch_width,
        pixel_spacing=pixel_spacing,
        surface_normal=rot.apply([0.0, 0.0, 1.0]),
    )


@dataclass
class CurvedPatch:
    center_index: int
    length_scale: float
    """Distance from the patch center to its edge, in meters.

    Multiplying a curvature by it gives a number without units, which can be compared
    across patch sizes.
    """
    patch: npt.NDArray[np.float64]
    patch_width: int
    pc1_curvature: float
    pc1_direction: npt.NDArray[np.float64]
    pc2_curvature: float
    pc2_direction: npt.NDArray[np.float64]
    surface_normal: npt.NDArray[np.float64]
    tilted_normal: npt.NDArray[np.float64]


@st.composite
def curved_patch(
    draw: st.DrawFn, min_curvature_gap: float = 0.02, max_curvature_gap: float = 0.1
) -> CurvedPatch:
    """Generate a square sensor patch on a surface with known principal curvatures.

    The patch is a grid on z = (pc1_curvature * x^2 + pc2_curvature * y^2) / 2,
    rotated by a generated rotation. It is centered on x = y = 0, because the true
    values are known exactly there: the principal curvatures are pc1_curvature and
    pc2_curvature, the principal directions are the x and y axes, and the surface
    normal is the z axis (all rotated with the patch). Patches from a sensor can be
    centered anywhere on a surface.

    Curvatures are drawn relative to the size of the patch, so patches of every size
    bend by a similar amount.

    Args:
        draw: The Hypothesis draw function.
        min_curvature_gap: Smallest difference between the principal curvatures, as a
            fraction of 1 / length_scale.
        max_curvature_gap: Largest such difference.

    Returns:
        The patch and the values it was generated from. Its point cloud has shape
        (patch_width**2, 4) in row-major pixel order. Columns are x, y, z and a
        semantic ID, which is 1 (on object) for every point. `tilted_normal` is the
        surface normal tilted by 10 to 20 degrees, like an inaccurate estimate.
    """
    rot = draw(rotation())
    patch_width = draw(st.integers(min_value=16, max_value=64))
    length_scale = draw(st.floats(min_value=1e-5, max_value=1e-1))
    pc2_curvature = draw(st.floats(min_value=-0.1, max_value=0.05)) / length_scale
    gap = draw(st.floats(min_value=min_curvature_gap, max_value=max_curvature_gap))
    pc1_curvature = pc2_curvature + gap / length_scale
    tilt = np.radians(draw(st.floats(min_value=10.0, max_value=20.0)))
    tilt_direction = draw(st.floats(min_value=0.0, max_value=2 * np.pi))

    offsets = (np.arange(patch_width) - patch_width // 2) * (
        length_scale / (patch_width // 2)
    )
    x, y = np.meshgrid(offsets, offsets)
    z = (pc1_curvature * x**2 + pc2_curvature * y**2) / 2
    locations = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    return CurvedPatch(
        center_index=patch_width * (patch_width // 2) + patch_width // 2,
        length_scale=length_scale,
        patch=np.column_stack([rot.apply(locations), np.ones(x.size)]),
        patch_width=patch_width,
        pc1_curvature=pc1_curvature,
        pc1_direction=rot.apply([1.0, 0.0, 0.0]),
        pc2_curvature=pc2_curvature,
        pc2_direction=rot.apply([0.0, 1.0, 0.0]),
        surface_normal=rot.apply([0.0, 0.0, 1.0]),
        tilted_normal=rot.apply(
            [
                np.sin(tilt) * np.cos(tilt_direction),
                np.sin(tilt) * np.sin(tilt_direction),
                np.cos(tilt),
            ]
        ),
    )


def keep_on_object(
    patch: npt.NDArray[np.float64], pixel_indices: list[int]
) -> npt.NDArray[np.float64]:
    """Return a copy of the patch where only the given pixels are on the object."""
    result = patch.copy()
    result[:, 3] = 0
    result[pixel_indices, 3] = 1
    return result
