# Copyright 2025-2026 Thousand Brains Project
# Copyright 2024 Numenta Inc.
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

import unittest

from tbp.monty.frameworks.actions.actions import SlideAlongSurface
from tbp.monty.frameworks.agents import AgentID
from tbp.monty.frameworks.utils.plot_utils_dev import get_action_name


class GetActionNameTest(unittest.TestCase):
    def test_is_match_step_on_object(self) -> None:
        name = get_action_name(
            action_stats=[], step=0, is_match_step=True, obs_on_object=True
        )
        self.assertEqual(name, "updating possible matches")

    def test_is_match_step_not_on_object(self) -> None:
        name = get_action_name(
            action_stats=[], step=0, is_match_step=True, obs_on_object=False
        )
        self.assertEqual(name, "patch not on object")

    def test_not_match_step_step_0(self) -> None:
        name = get_action_name(
            action_stats=[], step=0, is_match_step=False, obs_on_object=False
        )
        self.assertEqual(name, "not moved yet")

    def test_not_match_step_action_none(self) -> None:
        name = get_action_name(
            action_stats=[[None, None, {}]],
            step=1,
            is_match_step=False,
            obs_on_object=False,
        )
        self.assertEqual(name, "None")

    def test_not_match_step_action_name(self) -> None:
        actions = [
            SlideAlongSurface(
                agent_id=AgentID("agent_id_0"),
                distance=13,
                direction=(1, 2, 3),
                standoff_distance=4,
            )
        ]
        name = get_action_name(
            action_stats=[[actions, {}]],
            step=1,
            is_match_step=False,
            obs_on_object=False,
        )
        self.assertEqual(
            name,
            "slide_along_surface - distance:13,direction:(1, 2, 3),standoff_distance:4",
        )
