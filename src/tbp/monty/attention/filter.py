# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

from collections.abc import Collection
from typing import Protocol

import numpy as np

from tbp.monty.attention.voxel_grid import VoxelGrid
from tbp.monty.cmp import HasOptionalLocation


class Filter(Protocol):
    def __call__[T: HasOptionalLocation](
        self, voxel_grid: VoxelGrid, entries: Collection[T]
    ) -> list[T]: ...


class NoopFilter(Filter):
    """Pass every entry through unchanged."""

    def __call__[T: HasOptionalLocation](
        self,
        voxel_grid: VoxelGrid,  # noqa: ARG002
        entries: Collection[T],
    ) -> list[T]:
        """Return the entries unchanged.

        Args:
            voxel_grid: Unused.
            entries: The entries to (not) filter.

        Returns:
            The entries, unfiltered.
        """
        return list(entries)


class HardFilter(Filter):
    """Keep only the entries that fall within a positively weighted voxel.

    Rules:
        - If the attention grid is empty, let all entries through. Otherwise...
        - If all voxels are inhibited (negative-weighted), allow all entries to pass
            that do not land in negative voxels.
        - If an entry does not fall within a voxel, filter it out. Otherwise...
        - If the entries' voxel weight is <= 0, filter the entry out. Otherwise,
            let it through.
    """

    def __call__[T: HasOptionalLocation](
        self, voxel_grid: VoxelGrid, entries: Collection[T]
    ) -> list[T]:
        """Filter the entries against the grid.

        Args:
            voxel_grid: The current voxel grid.
            entries: The entries to filter.

        Returns:
            The entries filtered according to the rules.
        """
        if len(voxel_grid) == 0 or len(entries) == 0:
            return list(entries)

        located = [e for e in entries if e.location is not None]
        unlocated = [e for e in entries if e.location is None]
        if not located:
            return unlocated

        points = np.array([e.location for e in located])
        voxel_weights = voxel_grid.weights_at_points(points, fill_value=np.nan)

        all_inhibited = bool((voxel_grid.weights() < 0).all())

        kept = [
            entry
            for entry, voxel_weight in zip(located, voxel_weights, strict=True)
            if voxel_weight > 0 or (all_inhibited and np.isnan(voxel_weight))
        ]
        return kept + unlocated
