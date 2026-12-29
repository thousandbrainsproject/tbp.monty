# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import ClassVar, Protocol

import numpy as np
import pandas as pd

from tbp.monty.attention.decay import LinearWeightDecay, VoxelGridWeightDecay
from tbp.monty.attention.filter import Filter, HardFilter
from tbp.monty.attention.goal_filter import GoalFilter, HardGoalFilter
from tbp.monty.attention.merge import Union, VoxelGridMerge
from tbp.monty.attention.telemetry import (
    AttentionSystemTelemetry,
    NoopAttentionSystemTelemetry,
)
from tbp.monty.attention.voxel_grid import (
    VOXEL_LEVELS,
    VoxelGrid,
    voxelize_and_bin_points,
)
from tbp.monty.attention.weight_pooler import WeightPooler, negative_priority_max_pool
from tbp.monty.cmp import AttentionRegion, Goal, Message
from tbp.monty.memento import Memento


@dataclass
class FilteredGoals:
    sm_goals: dict[str, Collection[Goal]]
    lm_goals: dict[str, Collection[Goal]]


class AttentionSystem(Protocol):
    def step(self) -> None:
        """Steps the attention system prior to any filtering."""
        ...

    def filter_sm_percepts(
        self, sm_percepts: dict[str, Message], regions: Sequence[AttentionRegion]
    ) -> dict[str, Message]:
        """Filters the sensor module percepts.

        Args:
            sm_percepts: A to-be-filtered dictionary mapping sensor module IDs to their
                percept messages.
            regions: Latest attention regions.

        Returns:
            A dictionary of filtered sensor module percepts.
        """
        ...

    def filter_goals(
        self,
        sm_goals: dict[str, Collection[Goal]],
        lm_goals: dict[str, Collection[Goal]],
        regions: Sequence[AttentionRegion],
    ) -> FilteredGoals:
        """Filters the sensor and learning module goals.

        Args:
            sm_goals: A to-be-filtered dictionary mapping sensor module IDs to their
                goal messages.
            lm_goals: A to-be-filtered dictionary mapping learning module IDs to their
                goal messages.
            regions: Latest attention regions.

        Returns:
            Filtered sensor module and learning module goals.
        """
        ...

    def reset(self) -> None: ...

    def state_dict(self) -> Memento: ...


class NoopAttentionSystem(AttentionSystem):
    def step(self) -> None:
        pass

    def filter_sm_percepts(
        self,
        sm_percepts: dict[str, Message],
        regions: Sequence[AttentionRegion],  # noqa: ARG002
    ) -> dict[str, Message]:
        return sm_percepts

    def filter_goals(
        self,
        sm_goals: dict[str, Collection[Goal]],
        lm_goals: dict[str, Collection[Goal]],
        regions: Sequence[AttentionRegion],  # noqa: ARG002
    ) -> FilteredGoals:
        return FilteredGoals(sm_goals=sm_goals, lm_goals=lm_goals)

    def reset(self) -> None:
        """Nothing to reset."""

    def state_dict(self) -> Memento:
        return {}


class DefaultAttentionSystem(AttentionSystem):
    WEIGHT_EXPIRATION_TOLERANCE: ClassVar[float] = 1e-6
    """Voxels whose weight magnitude falls below this are expired from the grid."""

    _voxel_size: float
    _weight_pooler: WeightPooler
    _decay: VoxelGridWeightDecay
    _merge: VoxelGridMerge
    _goal_filter: GoalFilter
    _grid: VoxelGrid
    _percept_filter: Filter

    def __init__(
        self,
        voxel_size: float = 0.005,
        weight_pooler: WeightPooler = negative_priority_max_pool,
        decay: VoxelGridWeightDecay | None = None,
        merge: VoxelGridMerge | None = None,
        goal_filter: GoalFilter | None = None,
        percept_filter: Filter | None = None,
        telemetry: AttentionSystemTelemetry | None = None,
    ) -> None:
        self._voxel_size = voxel_size
        self._weight_pooler = weight_pooler
        self._decay = LinearWeightDecay() if decay is None else decay
        self._merge = Union() if merge is None else merge
        self._goal_filter = HardGoalFilter() if goal_filter is None else goal_filter
        self._percept_filter = (
            HardFilter() if percept_filter is None else percept_filter
        )
        self._grid = VoxelGrid.empty(self._voxel_size)
        self._telemetry = (
            NoopAttentionSystemTelemetry() if telemetry is None else telemetry
        )

    @classmethod
    def expire(cls, grid: VoxelGrid) -> VoxelGrid:
        """Returns the grid removing voxels with weights close enough to zero."""
        data = grid.to_pandas()
        if len(data) == 0:
            return grid
        expiring = data["weight"].abs() < cls.WEIGHT_EXPIRATION_TOLERANCE
        if np.any(expiring):
            return VoxelGrid.from_pandas(grid.voxel_size, data[~expiring])
        return grid

    def step(self) -> None:
        self._decay(self._grid)
        self._grid = DefaultAttentionSystem.expire(self._grid)

    def filter_sm_percepts(
        self,
        sm_percepts: dict[str, Message],
        regions: Sequence[AttentionRegion],
    ) -> dict[str, Message]:
        proposed_grid = self._voxelize_attention_regions(regions)
        self._telemetry.proposed_grid(proposed_grid)

        self._grid = self._merge(self._grid, proposed_grid)
        self._telemetry.grid(self._grid)

        sm_percepts_to_delete = []
        for sm_id, sm_percept in sm_percepts.items():
            filtered_percept = self._percept_filter(self._grid, [sm_percept])
            if filtered_percept:
                sm_percepts[sm_id] = filtered_percept[0]
            else:
                sm_percepts_to_delete.append(sm_id)

        for sm_id in sm_percepts_to_delete:
            del sm_percepts[sm_id]

        return sm_percepts

    def filter_goals(
        self,
        sm_goals: dict[str, Collection[Goal]],
        lm_goals: dict[str, Collection[Goal]],
        regions: Sequence[AttentionRegion],
    ) -> FilteredGoals:
        proposed_grid = self._voxelize_attention_regions(regions)
        self._telemetry.proposed_grid(proposed_grid)

        self._grid = self._merge(self._grid, proposed_grid)
        self._telemetry.grid(self._grid)

        sm_ids_to_delete = []
        for sm_id, sm_goals_list in sm_goals.items():
            filtered_goals = self._goal_filter(self._grid, list(sm_goals_list))
            if filtered_goals:
                sm_goals[sm_id] = filtered_goals
            else:
                sm_ids_to_delete.append(sm_id)
        for sm_id in sm_ids_to_delete:
            del sm_goals[sm_id]

        lm_ids_to_delete = []
        for lm_id, lm_goals_list in lm_goals.items():
            filtered_goals = self._goal_filter(self._grid, list(lm_goals_list))
            if filtered_goals:
                lm_goals[lm_id] = filtered_goals
            else:
                lm_ids_to_delete.append(lm_id)
        for lm_id in lm_ids_to_delete:
            del lm_goals[lm_id]

        return FilteredGoals(sm_goals=sm_goals, lm_goals=lm_goals)

    def reset(self) -> None:
        self._grid = VoxelGrid.empty(self._voxel_size)
        self._telemetry.reset()

    def state_dict(self) -> Memento:
        return {"grid": self._grid, "telemetry": self._telemetry.state_dict()}

    def _voxelize_attention_regions(
        self, regions: Sequence[AttentionRegion]
    ) -> VoxelGrid:
        """Voxelize regions into a grid.

        Args:
            regions: The regions to voxelize.

        Returns:
            The grid built from the provided regions.
        """
        region = AttentionRegion.concat(regions)
        if len(region) == 0:
            return VoxelGrid.empty(self._voxel_size)

        points = voxelize_and_bin_points(
            self._voxel_size,
            region.locations,
            region.weights,
        )

        df = self._pool_weights(points)

        return VoxelGrid.from_pandas(self._voxel_size, df)

    def _pool_weights(self, points: pd.DataFrame) -> pd.DataFrame:
        weights = points.groupby("voxel")["weight"].agg(self._weight_pooler)
        return pd.DataFrame(
            {"weight": weights.to_numpy()},
            index=pd.MultiIndex.from_tuples(weights.index, names=VOXEL_LEVELS),
        )
