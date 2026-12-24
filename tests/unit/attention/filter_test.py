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
from unittest.mock import MagicMock

from hypothesis import given
from hypothesis import strategies as st

from tbp.monty.attention.filter import HardFilter, NoopFilter
from tbp.monty.attention.voxel_grid import VoxelGrid
from tbp.monty.cmp import Goal, Message
from tests.strategies.cmp import goals, goals_at, messages, messages_at
from tests.unit.attention.strategies import (
    VoxelGridAndEntries,
    all_negative_default_attention_system_weights,
    default_voxel_grid,
    voxel_grid_and_entries,
    with_negative_default_attention_system_weights,
    with_positive_default_attention_system_weights,
)


class NoopFilterTest(unittest.TestCase):
    @given(entries=goals())
    def test_noop_filter_returns_all_goals(self, entries: list[Goal]) -> None:
        self.assertEqual(NoopFilter()(MagicMock(), entries), entries)

    @given(entries=messages())
    def test_noop_filter_returns_all_messages(self, entries: list[Message]) -> None:
        self.assertEqual(NoopFilter()(MagicMock(), entries), entries)


class HardFilterTest(unittest.TestCase):
    @given(voxel_grid=default_voxel_grid(voxels_strategy=st.just([])), entries=goals())
    def test_out_of_grid_goals_pass_when_grid_is_empty(
        self, voxel_grid: VoxelGrid, entries: list[Goal]
    ) -> None:
        self.assertEqual(HardFilter()(voxel_grid, entries), entries)

    @given(
        voxel_grid=default_voxel_grid(voxels_strategy=st.just([])), entries=messages()
    )
    def test_out_of_grid_messages_pass_when_grid_is_empty(
        self, voxel_grid: VoxelGrid, entries: list[Message]
    ) -> None:
        self.assertEqual(HardFilter()(voxel_grid, entries), entries)

    @given(
        grid_and_goals=voxel_grid_and_entries(
            entries_strategy=goals_at,
            weights_strategy=all_negative_default_attention_system_weights,
        )
    )
    def test_out_of_grid_goals_pass_when_all_voxel_weights_are_negative(
        self, grid_and_goals: VoxelGridAndEntries[Goal]
    ) -> None:
        voxel_grid = grid_and_goals.voxel_grid
        goals = grid_and_goals.entries_out_of_grid
        self.assertEqual(HardFilter()(voxel_grid, goals), goals)

    @given(
        grid_and_messages=voxel_grid_and_entries(
            entries_strategy=messages_at,
            weights_strategy=all_negative_default_attention_system_weights,
        )
    )
    def test_out_of_grid_messages_pass_when_all_voxel_weights_are_negative(
        self, grid_and_messages: VoxelGridAndEntries[Message]
    ) -> None:
        voxel_grid = grid_and_messages.voxel_grid
        messages = grid_and_messages.entries_out_of_grid
        self.assertEqual(HardFilter()(voxel_grid, messages), messages)

    @given(
        grid_and_goals=voxel_grid_and_entries(
            entries_strategy=goals_at,
            weights_strategy=with_positive_default_attention_system_weights,
        )
    )
    def test_out_of_grid_goals_filtered_out_when_there_are_voxels_with_positive_weights(
        self, grid_and_goals: VoxelGridAndEntries[Goal]
    ) -> None:
        voxel_grid = grid_and_goals.voxel_grid
        goals = grid_and_goals.entries_out_of_grid
        self.assertEqual(HardFilter()(voxel_grid, goals), [])

    @given(
        grid_and_messages=voxel_grid_and_entries(
            entries_strategy=messages_at,
            weights_strategy=with_positive_default_attention_system_weights,
        )
    )
    def test_out_of_grid_messages_filtered_out_when_there_are_voxels_with_positive_weights(  # noqa: E501
        self, grid_and_messages: VoxelGridAndEntries[Message]
    ) -> None:
        voxel_grid = grid_and_messages.voxel_grid
        messages = grid_and_messages.entries_out_of_grid
        self.assertEqual(HardFilter()(voxel_grid, messages), [])

    @given(
        grid_and_goals=voxel_grid_and_entries(
            entries_strategy=goals_at,
            weights_strategy=with_negative_default_attention_system_weights,
        )
    )
    def test_goals_in_voxels_with_negative_weights_filtered(
        self, grid_and_goals: VoxelGridAndEntries[Goal]
    ) -> None:
        voxel_grid = grid_and_goals.voxel_grid
        goals = grid_and_goals.entries_in_negative_weight_grid
        kept = HardFilter()(voxel_grid, goals)
        self.assertEqual(kept, [])

    @given(
        grid_and_messages=voxel_grid_and_entries(
            entries_strategy=messages_at,
            weights_strategy=with_negative_default_attention_system_weights,
        )
    )
    def test_messages_in_voxels_with_negative_weights_filtered(
        self, grid_and_messages: VoxelGridAndEntries[Message]
    ) -> None:
        voxel_grid = grid_and_messages.voxel_grid
        messages = grid_and_messages.entries_in_negative_weight_grid
        kept = HardFilter()(voxel_grid, messages)
        self.assertEqual(kept, [])

    @given(
        grid_and_goals=voxel_grid_and_entries(
            entries_strategy=goals_at,
            weights_strategy=with_positive_default_attention_system_weights,
        )
    )
    def test_goals_in_voxels_with_positive_weights_pass(
        self, grid_and_goals: VoxelGridAndEntries[Goal]
    ) -> None:
        voxel_grid = grid_and_goals.voxel_grid
        goals = grid_and_goals.entries_in_positive_weight_grid
        kept = HardFilter()(voxel_grid, goals)
        self.assertEqual(kept, goals)

    @given(
        grid_and_messages=voxel_grid_and_entries(
            entries_strategy=messages_at,
            weights_strategy=with_positive_default_attention_system_weights,
        )
    )
    def test_messages_in_voxels_with_positive_weights_pass(
        self, grid_and_messages: VoxelGridAndEntries[Message]
    ) -> None:
        voxel_grid = grid_and_messages.voxel_grid
        messages = grid_and_messages.entries_in_positive_weight_grid
        kept = HardFilter()(voxel_grid, messages)
        self.assertEqual(kept, messages)
