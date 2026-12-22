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
from collections.abc import Collection
from unittest.mock import ANY, MagicMock, patch, sentinel

import hypothesis
import pandas as pd
from hypothesis import given

from tbp.monty.attention.attention_system import (
    DefaultAttentionSystem,
    NoopAttentionSystem,
)
from tbp.monty.attention.voxel_grid import VoxelGrid
from tbp.monty.cmp import AttentionRegion, Goal, Message
from tests.strategies.cmp import attention_regions
from tests.strategies.monty import lm_goals, sm_goals, sm_percepts
from tests.unit.attention import strategies


class NoopAttentionSystemTest(unittest.TestCase):
    @given(sm_percepts=sm_percepts(), regions=attention_regions())
    def test_filter_sm_percepts_does_not_filter_out_any_percepts(
        self, sm_percepts: dict[str, Message], regions: list[AttentionRegion]
    ) -> None:
        system = NoopAttentionSystem()

        filtered_percepts = system.filter_sm_percepts(sm_percepts, regions)

        self.assertDictEqual(filtered_percepts, sm_percepts)

    @given(lm_goals=lm_goals(), sm_goals=sm_goals(), regions=attention_regions())
    def test_filter_goals_does_not_filter_out_any_goals(
        self,
        lm_goals: dict[str, Collection[Goal]],
        sm_goals: dict[str, Collection[Goal]],
        regions: list[AttentionRegion],
    ) -> None:
        system = NoopAttentionSystem()

        filtered_goals = system.filter_goals(sm_goals, lm_goals, regions)

        self.assertDictEqual(filtered_goals.lm_goals, lm_goals)
        self.assertDictEqual(filtered_goals.sm_goals, sm_goals)

    @given(
        lm_goals=lm_goals(),
        sm_goals=sm_goals(),
        sm_percepts=sm_percepts(),
        regions=attention_regions(),
    )
    def test_reset_does_nothing(
        self,
        lm_goals: dict[str, Collection[Goal]],
        sm_goals: dict[str, Collection[Goal]],
        sm_percepts: dict[str, Message],
        regions: list[AttentionRegion],
    ) -> None:
        system = NoopAttentionSystem()
        filtered_percepts_1 = system.filter_sm_percepts(sm_percepts, regions)
        filtered_goals_1 = system.filter_goals(sm_goals, lm_goals, regions)
        self.assertDictEqual(filtered_percepts_1, sm_percepts)
        self.assertDictEqual(filtered_goals_1.lm_goals, lm_goals)
        self.assertDictEqual(filtered_goals_1.sm_goals, sm_goals)

        system.reset()

        filtered_percepts_2 = system.filter_sm_percepts(sm_percepts, regions)
        filtered_goals_2 = system.filter_goals(sm_goals, lm_goals, regions)
        self.assertDictEqual(filtered_percepts_1, filtered_percepts_2)
        self.assertDictEqual(filtered_goals_1.lm_goals, filtered_goals_2.lm_goals)
        self.assertDictEqual(filtered_goals_1.sm_goals, filtered_goals_2.sm_goals)

    def test_state_dict_returns_empty_memento(self) -> None:
        system = NoopAttentionSystem()
        memento = system.state_dict()
        self.assertDictEqual(memento, {})


class DefaultAttentionSystemTest(unittest.TestCase):
    @given(grid=strategies.default_voxel_grid())
    def test_expire_removes_voxels_with_weights_below_weight_expiration_tolerance(
        self, grid: VoxelGrid
    ) -> None:
        hypothesis.note(grid.to_pandas()["weight"])
        result = DefaultAttentionSystem.expire(grid)
        self.assertFalse(
            (
                result.to_pandas()["weight"].abs()
                < DefaultAttentionSystem.WEIGHT_EXPIRATION_TOLERANCE
            ).any()
        )

    @patch("tbp.monty.cmp.AttentionRegion.concat")
    def test_voxelize_attention_regions_concatenates_regions(
        self, mock_concat: MagicMock
    ) -> None:
        system = DefaultAttentionSystem()
        system._voxelize_attention_regions(sentinel.regions)
        mock_concat.assert_called_once_with(sentinel.regions)

    @patch("tbp.monty.cmp.AttentionRegion.concat")
    def test_voxelize_attention_regions_concatenates_regions_returns_empty_voxel_grid_when_concatenated_region_is_empty(  # noqa: E501
        self, mock_concat: MagicMock
    ) -> None:
        mock_region = MagicMock()
        mock_region.__len__.return_value = 0
        mock_concat.return_value = mock_region
        system = DefaultAttentionSystem()

        grid = system._voxelize_attention_regions(sentinel.regions)

        mock_concat.assert_called_once_with(sentinel.regions)
        self.assertEqual(len(grid), 0)

    @given(voxel_grid=strategies.default_voxel_grid())
    @patch("tbp.monty.attention.attention_system.DefaultAttentionSystem._pool_weights")
    @patch("tbp.monty.attention.attention_system.voxelize_and_bin_points")
    @patch("tbp.monty.cmp.AttentionRegion.concat")
    def test_voxelize_attention_regions_voxelizes_and_bins_points_when_concatenated_region_is_not_empty(  # noqa: E501
        self,
        mock_concat: MagicMock,
        mock_voxelize_and_bin_points: MagicMock,
        mock_pool_weights: MagicMock,
        voxel_grid: VoxelGrid,
    ) -> None:
        mock_region = MagicMock()
        mock_region.__len__.return_value = 1
        mock_concat.return_value = mock_region
        mock_pool_weights.return_value = voxel_grid.to_pandas()
        system = DefaultAttentionSystem(voxel_size=voxel_grid.voxel_size)

        system._voxelize_attention_regions(sentinel.regions)

        mock_voxelize_and_bin_points.assert_called_once_with(
            system._voxel_size,
            mock_region.locations,
            mock_region.weights,
        )

    @given(voxel_grid=strategies.default_voxel_grid())
    @patch("tbp.monty.attention.attention_system.DefaultAttentionSystem._pool_weights")
    @patch("tbp.monty.attention.attention_system.voxelize_and_bin_points")
    @patch("tbp.monty.cmp.AttentionRegion.concat")
    def test_voxelize_attention_regions_pools_weights(
        self,
        mock_concat: MagicMock,
        mock_voxelize_and_bin_points: MagicMock,
        mock_pool_weights: MagicMock,
        voxel_grid: VoxelGrid,
    ) -> None:
        mock_region = MagicMock()
        mock_region.__len__.return_value = 1
        mock_concat.return_value = mock_region
        mock_voxelize_and_bin_points.return_value = sentinel.points
        mock_pool_weights.return_value = voxel_grid.to_pandas()
        system = DefaultAttentionSystem(voxel_size=voxel_grid.voxel_size)

        system._voxelize_attention_regions(sentinel.regions)

        mock_pool_weights.assert_called_once_with(sentinel.points)

    @given(voxel_grid=strategies.default_voxel_grid())
    @patch("tbp.monty.attention.attention_system.DefaultAttentionSystem._pool_weights")
    @patch("tbp.monty.attention.attention_system.voxelize_and_bin_points")
    @patch("tbp.monty.cmp.AttentionRegion.concat")
    def test_voxelize_attention_regions_creates_voxel_grid(
        self,
        mock_concat: MagicMock,
        mock_voxelize_and_bin_points: MagicMock,  # noqa: ARG002
        mock_pool_weights: MagicMock,
        voxel_grid: VoxelGrid,
    ) -> None:
        mock_region = MagicMock()
        mock_region.__len__.return_value = 1
        mock_concat.return_value = mock_region
        mock_pool_weights.return_value = voxel_grid.to_pandas()
        system = DefaultAttentionSystem(voxel_size=voxel_grid.voxel_size)

        grid = system._voxelize_attention_regions(sentinel.regions)

        pd.testing.assert_frame_equal(grid.to_pandas(), voxel_grid.to_pandas())
        self.assertEqual(grid.voxel_size, voxel_grid.voxel_size)

    @given(sm_percepts=sm_percepts(), regions=attention_regions())
    def test_filter_sm_percepts_does_not_filter_out_any_percepts(
        self, sm_percepts: dict[str, Message], regions: list[AttentionRegion]
    ) -> None:
        system = DefaultAttentionSystem()

        filtered_percepts = system.filter_sm_percepts(sm_percepts, regions)

        self.assertDictEqual(filtered_percepts, sm_percepts)

    @given(regions=attention_regions())
    @patch(
        "tbp.monty.attention.attention_system.DefaultAttentionSystem._voxelize_attention_regions"
    )
    def test_filter_sm_percepts_voxelizes_attention_regions(
        self,
        mock_voxelize_attention_regions: MagicMock,
        regions: list[AttentionRegion],
    ) -> None:
        system = DefaultAttentionSystem(merge=MagicMock())

        system.filter_sm_percepts(MagicMock(), regions)

        mock_voxelize_attention_regions.assert_called_once_with(regions)

    @given(regions=attention_regions())
    @patch(
        "tbp.monty.attention.attention_system.DefaultAttentionSystem._voxelize_attention_regions"
    )
    def test_filter_sm_percepts_updates_telemetry_with_proposed_grid(
        self,
        mock_voxelize_attention_regions: MagicMock,
        regions: list[AttentionRegion],
    ) -> None:
        mock_telemetry = MagicMock()
        system = DefaultAttentionSystem(merge=MagicMock(), telemetry=mock_telemetry)

        system.filter_sm_percepts(MagicMock(), regions)

        mock_telemetry.proposed_grid.assert_called_once_with(
            mock_voxelize_attention_regions.return_value
        )

    @given(regions=attention_regions())
    def test_filter_sm_percepts_decays_current_grid(
        self,
        regions: list[AttentionRegion],
    ) -> None:
        mock_decay = MagicMock()
        system = DefaultAttentionSystem(decay=mock_decay)
        current_grid = system._grid

        system.filter_sm_percepts(MagicMock(), regions)

        mock_decay.assert_called_once_with(current_grid)

    @given(regions=attention_regions())
    @patch("tbp.monty.attention.attention_system.DefaultAttentionSystem.expire")
    def test_filter_sm_percepts_expires_current_grid(
        self, mock_expire: MagicMock, regions: list[AttentionRegion]
    ) -> None:
        mock_merge = MagicMock()
        system = DefaultAttentionSystem(merge=mock_merge)
        current_grid = system._grid

        system.filter_sm_percepts(MagicMock(), regions)

        mock_expire.assert_called_once_with(current_grid)
        mock_merge.assert_called_once_with(mock_expire.return_value, ANY)

    @given(regions=attention_regions())
    @patch("tbp.monty.attention.attention_system.DefaultAttentionSystem.expire")
    @patch(
        "tbp.monty.attention.attention_system.DefaultAttentionSystem._voxelize_attention_regions"
    )
    def test_filter_sm_percepts_merges_current_grid_with_proposed_grid(
        self,
        mock_voxelize_attention_regions: MagicMock,
        mock_expire: MagicMock,
        regions: list[AttentionRegion],
    ) -> None:
        mock_merge = MagicMock()
        system = DefaultAttentionSystem(merge=mock_merge)
        mock_voxelize_attention_regions.return_value = sentinel.proposed_grid
        mock_expire.return_value = sentinel.current_grid

        system.filter_sm_percepts(MagicMock(), regions)

        mock_merge.assert_called_once_with(
            sentinel.current_grid, sentinel.proposed_grid
        )
        self.assertEqual(system._grid, mock_merge.return_value)

    def test_filter_sm_percepts_updates_telemetry_with_merged_grid(self) -> None:
        mock_merge = MagicMock()
        mock_telemetry = MagicMock()
        system = DefaultAttentionSystem(merge=mock_merge, telemetry=mock_telemetry)

        system.filter_sm_percepts(MagicMock(), MagicMock())

        mock_telemetry.grid.assert_called_once_with(mock_merge.return_value)

    @given(sm_percepts=sm_percepts(), regions=attention_regions())
    def test_filter_sm_percepts_returns_percepts_passed_through_the_percept_filter(
        self,
        sm_percepts: dict[str, Message],
        regions: list[AttentionRegion],
    ) -> None:
        mock_merge = MagicMock()
        mock_merge.return_value = sentinel.grid
        mock_percept_filter = MagicMock()
        system = DefaultAttentionSystem(
            merge=mock_merge, percept_filter=mock_percept_filter
        )
        sm_percept_calls = []
        for sm_id, sm_percepts_ in sm_percepts.items():
            sm_percept_calls.append((sm_id, sm_percepts_))

        filtered_percepts = system.filter_sm_percepts(sm_percepts, regions)

        for sm_id, sm_percepts_ in sm_percept_calls:
            mock_percept_filter.assert_any_call(sentinel.grid, [sm_percepts_])
            self.assertIs(filtered_percepts[sm_id], mock_percept_filter.return_value[0])

    @given(sm_percepts=sm_percepts(), regions=attention_regions())
    def test_filter_sm_percepts_deletes_percepts_filtered_through_the_percept_filter(
        self,
        sm_percepts: dict[str, Message],
        regions: list[AttentionRegion],
    ) -> None:
        mock_merge = MagicMock()
        mock_merge.return_value = sentinel.grid
        mock_percept_filter = MagicMock()
        mock_percept_filter.return_value = []
        system = DefaultAttentionSystem(
            merge=mock_merge, percept_filter=mock_percept_filter
        )
        sm_percept_calls = []
        for sm_id, sm_percepts_ in sm_percepts.items():
            sm_percept_calls.append((sm_id, sm_percepts_))

        filtered_percepts = system.filter_sm_percepts(sm_percepts, regions)

        for sm_id, sm_percepts_ in sm_percept_calls:
            mock_percept_filter.assert_any_call(sentinel.grid, [sm_percepts_])
            self.assertNotIn(sm_id, filtered_percepts)

    @given(regions=attention_regions())
    @patch(
        "tbp.monty.attention.attention_system.DefaultAttentionSystem._voxelize_attention_regions"
    )
    def test_filter_goals_voxelizes_attention_regions(
        self,
        mock_voxelize_attention_regions: MagicMock,
        regions: list[AttentionRegion],
    ) -> None:
        system = DefaultAttentionSystem(merge=MagicMock())

        system.filter_goals(MagicMock(), MagicMock(), regions)

        mock_voxelize_attention_regions.assert_called_once_with(regions)

    @given(regions=attention_regions())
    @patch(
        "tbp.monty.attention.attention_system.DefaultAttentionSystem._voxelize_attention_regions"
    )
    def test_filter_goals_updates_telemetry_with_proposed_grid(
        self,
        mock_voxelize_attention_regions: MagicMock,
        regions: list[AttentionRegion],
    ) -> None:
        mock_telemetry = MagicMock()
        system = DefaultAttentionSystem(merge=MagicMock(), telemetry=mock_telemetry)

        system.filter_goals(MagicMock(), MagicMock(), regions)

        mock_telemetry.proposed_grid.assert_called_once_with(
            mock_voxelize_attention_regions.return_value
        )

    @given(regions=attention_regions())
    def test_filter_goals_does_not_decay_grid(
        self,
        regions: list[AttentionRegion],
    ) -> None:
        mock_decay = MagicMock()
        system = DefaultAttentionSystem(decay=mock_decay)

        system.filter_goals(MagicMock(), MagicMock(), regions)

        mock_decay.assert_not_called()

    @given(regions=attention_regions())
    @patch("tbp.monty.attention.attention_system.DefaultAttentionSystem.expire")
    def test_filter_goals_does_not_expire_grid(
        self, mock_expire: MagicMock, regions: list[AttentionRegion]
    ) -> None:
        mock_merge = MagicMock()
        system = DefaultAttentionSystem(merge=mock_merge)

        system.filter_goals(MagicMock(), MagicMock(), regions)

        mock_expire.assert_not_called()

    @given(regions=attention_regions())
    @patch(
        "tbp.monty.attention.attention_system.DefaultAttentionSystem._voxelize_attention_regions"
    )
    def test_filter_goals_merges_current_grid_with_proposed_grid(
        self,
        mock_voxelize_attention_regions: MagicMock,
        regions: list[AttentionRegion],
    ) -> None:
        mock_merge = MagicMock()
        system = DefaultAttentionSystem(merge=mock_merge)
        current_grid = system._grid
        mock_voxelize_attention_regions.return_value = sentinel.proposed_grid

        system.filter_goals(MagicMock(), MagicMock(), regions)

        mock_merge.assert_called_once_with(current_grid, sentinel.proposed_grid)
        self.assertEqual(system._grid, mock_merge.return_value)

    def test_filter_goals_updates_telemetry_with_merged_grid(self) -> None:
        mock_merge = MagicMock()
        mock_telemetry = MagicMock()
        system = DefaultAttentionSystem(merge=mock_merge, telemetry=mock_telemetry)

        system.filter_goals(MagicMock(), MagicMock(), MagicMock())

        mock_telemetry.grid.assert_called_once_with(mock_merge.return_value)

    @given(lm_goals=lm_goals(), sm_goals=sm_goals(), regions=attention_regions())
    def test_filter_goals_returns_goals_passed_through_the_goal_filter(
        self,
        lm_goals: dict[str, Collection[Goal]],
        sm_goals: dict[str, Collection[Goal]],
        regions: list[AttentionRegion],
    ) -> None:
        mock_merge = MagicMock()
        mock_merge.return_value = sentinel.grid
        mock_goal_filter = MagicMock()
        system = DefaultAttentionSystem(merge=mock_merge, goal_filter=mock_goal_filter)
        lm_goal_calls = []
        for lm_id, lm_goals_ in lm_goals.items():
            lm_goal_calls.append((lm_id, lm_goals_))
        sm_goal_calls = []
        for sm_id, sm_goals_ in sm_goals.items():
            sm_goal_calls.append((sm_id, sm_goals_))

        filtered_goals = system.filter_goals(sm_goals, lm_goals, regions)

        for lm_id, lm_goals_ in lm_goal_calls:
            mock_goal_filter.assert_any_call(sentinel.grid, lm_goals_)
            self.assertIs(filtered_goals.lm_goals[lm_id], mock_goal_filter.return_value)
        for sm_id, sm_goals_ in sm_goal_calls:
            mock_goal_filter.assert_any_call(sentinel.grid, sm_goals_)
            self.assertIs(filtered_goals.sm_goals[sm_id], mock_goal_filter.return_value)

    @given(lm_goals=lm_goals(), sm_goals=sm_goals(), regions=attention_regions())
    def test_filter_goals_deletes_goals_filtered_through_the_goal_filter(
        self,
        lm_goals: dict[str, Collection[Goal]],
        sm_goals: dict[str, Collection[Goal]],
        regions: list[AttentionRegion],
    ) -> None:
        mock_merge = MagicMock()
        mock_merge.return_value = sentinel.grid
        mock_goal_filter = MagicMock()
        mock_goal_filter.return_value = []
        system = DefaultAttentionSystem(merge=mock_merge, goal_filter=mock_goal_filter)
        lm_goal_calls = []
        for lm_id, lm_goals_ in lm_goals.items():
            lm_goal_calls.append((lm_id, lm_goals_))
        sm_goal_calls = []
        for sm_id, sm_goals_ in sm_goals.items():
            sm_goal_calls.append((sm_id, sm_goals_))

        filtered_goals = system.filter_goals(sm_goals, lm_goals, regions)

        for lm_id, lm_goals_ in lm_goal_calls:
            mock_goal_filter.assert_any_call(sentinel.grid, lm_goals_)
            self.assertNotIn(lm_id, filtered_goals.lm_goals)
        for sm_id, sm_goals_ in sm_goal_calls:
            mock_goal_filter.assert_any_call(sentinel.grid, sm_goals_)
            self.assertNotIn(sm_id, filtered_goals.sm_goals)

    @given(grid=strategies.default_voxel_grid())
    def test_reset_sets_grid_to_empty(self, grid: VoxelGrid) -> None:
        system = DefaultAttentionSystem(voxel_size=grid.voxel_size)
        system._grid = grid
        system.reset()
        self.assertEqual(len(system._grid), 0)

    def test_reset_resets_telemetry(self) -> None:
        mock_telemetry = MagicMock()
        system = DefaultAttentionSystem(telemetry=mock_telemetry)
        system.reset()
        mock_telemetry.reset.assert_called_once()

    def test_state_dict_returns_current_grid(self) -> None:
        system = DefaultAttentionSystem()
        system._grid = MagicMock()
        state = system.state_dict()
        self.assertIn("grid", state)
        self.assertEqual(state["grid"], system._grid)

    def test_state_dict_returns_telemetry_state_dict(self) -> None:
        mock_telemetry = MagicMock()
        system = DefaultAttentionSystem(telemetry=mock_telemetry)
        state = system.state_dict()
        self.assertIn("telemetry", state)
        self.assertEqual(state["telemetry"], mock_telemetry.state_dict.return_value)
