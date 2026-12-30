# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

from typing import cast

import hypothesis.strategies as st
import numpy as np
import numpy.typing as npt
import quaternion as qt

from tbp.monty.geometry import (
    OrientationMatrix,
    Rotation,
    SurfaceNormal,
    SurfacePoseVectors,
)
from tbp.monty.math import DEFAULT_TOLERANCE, VectorXYZ
from tests.strategies.arrays import float64_array


@st.composite
def orientation_matrix(draw: st.DrawFn) -> OrientationMatrix:  # noqa: ARG001
    return OrientationMatrix(Rotation.random().as_matrix())


@st.composite
def position(draw: st.DrawFn) -> VectorXYZ:
    x = draw(st.floats(min_value=-10.0, max_value=10.0))
    y = draw(st.floats(min_value=-10.0, max_value=10.0))
    z = draw(st.floats(min_value=-10.0, max_value=10.0))
    return x, y, z


@st.composite
def rotation(draw: st.DrawFn) -> Rotation:
    """Generates a random rotation as a Rotation object.

    Each quaternion component is kept away from zero, so the quaternion is never
    all zeros and can always be normalized.

    Args:
        draw: The Hypothesis draw function.

    Returns:
        A random rotation.
    """
    return Rotation.from_quat(
        np.array(
            [
                draw(
                    st.one_of(
                        st.floats(-1, -DEFAULT_TOLERANCE),
                        st.floats(DEFAULT_TOLERANCE, 1),
                    )
                )
                for _ in range(4)
            ],
            dtype=np.double,
        )
    )


@st.composite
def rotation_non_zero(draw: st.DrawFn) -> npt.NDArray[np.double]:
    """Generates a random non-zero rotation as a normalized quaternion.

    Args:
        draw: The Hypothesis draw function.

    Returns:
        A normalized quaternion representing a random non-zero rotation. np.double is
        used as that is what qt.from_float_array returns.
    """
    return cast(
        "npt.NDArray[np.double]",
        qt.from_float_array(
            np.array(
                [
                    draw(
                        st.one_of(
                            st.floats(-1, -DEFAULT_TOLERANCE),
                            st.floats(DEFAULT_TOLERANCE, 1),
                        )
                    )
                    for _ in range(4)
                ],
                dtype=np.double,
            )
        ).normalized(),
    )


@st.composite
def rotation_matrices(draw: st.DrawFn) -> npt.NDArray[np.float64]:
    """Generate multiple rotation matrices (numpy arrays).

    Args:
        draw: The Hypothesis draw function.

    Returns:
        Multiple rotation matrices of shape (N, 3, 3).
    """
    return Rotation.random(draw(st.integers(min_value=1, max_value=1000))).as_matrix()


@st.composite
def surface_normal(draw: st.DrawFn) -> SurfaceNormal:
    """Generates a random SurfaceNormal.

    Args:
        draw: The Hypothesis draw function.

    Returns:
        SurfaceNormal: A random surface normal.
    """
    return SurfaceNormal(draw(float64_array((3,))))


@st.composite
def surface_pose_vectors(draw: st.DrawFn) -> SurfacePoseVectors:  # noqa: ARG001
    """Generates a random SurfacePoseVectors instance.

    Args:
        draw: The Hypothesis draw function.

    Returns:
        SurfacePoseVectors: A random surface pose vectors instance.
    """
    return SurfacePoseVectors(Rotation.random().as_matrix())
