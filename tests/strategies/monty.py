# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

from hypothesis import strategies as st

from tbp.monty.cmp import Goal, Message
from tests.strategies.cmp import goals as cmp_goals
from tests.strategies.cmp import messages as cmp_messages
from tests.strategies.learning_modules import learning_module_id
from tests.strategies.sensor_modules import sensor_module_id


@st.composite
def lm_goals(draw: st.DrawFn) -> dict[str, list[Goal]]:
    """Generates a random lm_goals Monty goal buffer.

    Args:
        draw: A Hypothesis draw function.

    Returns:
        A dictionary mapping sending learning module IDs to collections of goals.
    """
    goals = draw(
        cmp_goals(sender_strategy=st.tuples(learning_module_id(), st.just("GSG")))
    )
    lm_goals: dict[str, list[Goal]] = {}
    for goal in goals:
        sender_id = goal.sender_id
        if sender_id not in lm_goals:
            lm_goals[sender_id] = []
        lm_goals[sender_id].append(goal)
    return lm_goals


@st.composite
def sm_goals(draw: st.DrawFn) -> dict[str, list[Goal]]:
    """Generates a random sm_goals Monty goal buffer.

    Args:
        draw: A Hypothesis draw function.

    Returns:
        A dictionary mapping sending sensor module IDs to collections of goals.
    """
    goals = draw(
        cmp_goals(sender_strategy=st.tuples(sensor_module_id(), st.just("SM")))
    )
    sm_goals: dict[str, list[Goal]] = {}
    for goal in goals:
        sender_id = goal.sender_id
        if sender_id not in sm_goals:
            sm_goals[sender_id] = []
        sm_goals[sender_id].append(goal)
    return sm_goals


@st.composite
def sm_percepts(draw: st.DrawFn) -> dict[str, Message]:
    """Generates a random sm_percepts Monty message buffer.

    Args:
        draw: A Hypothesis draw function.

    Returns:
        A dictionary mapping sending sensor module IDs to percepts.
    """
    messages = draw(
        cmp_messages(sender_strategy=st.tuples(sensor_module_id(), st.just("SM")))
    )
    return {m.sender_id: m for m in messages}
