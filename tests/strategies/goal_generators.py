# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

from typing import Any

import numpy as np
from hypothesis import strategies as st

from tbp.monty.frameworks.models.goal_generation import EvidenceGoalGenerator


@st.composite
def evidence_goal_generator(
    draw: st.DrawFn,
    goal_tolerances_strategy: st.SearchStrategy[dict[str, Any] | None] | None = None,
    elapsed_steps_factor_strategy: st.SearchStrategy[int] | None = None,
    min_post_goal_success_steps_strategy: st.SearchStrategy[float] | None = None,
    x_percent_scale_factor_strategy: st.SearchStrategy[float] | None = None,
    wait_growth_multiplier_strategy: st.SearchStrategy[float] | None = None,
) -> EvidenceGoalGenerator:
    if goal_tolerances_strategy is None:
        goal_tolerances_strategy = st.none()

    if elapsed_steps_factor_strategy is None:
        elapsed_steps_factor_strategy = st.integers(min_value=0)

    if min_post_goal_success_steps_strategy is None:
        min_post_goal_success_steps_strategy = st.one_of(
            st.integers(min_value=0),
            st.just(np.inf)
        )

    if x_percent_scale_factor_strategy is None:
        x_percent_scale_factor_strategy = st.floats(min_value=0.0, max_value=1.0)

    if wait_growth_multiplier_strategy is None:
        wait_growth_multiplier_strategy = st.floats(min_value=0.0)

    return EvidenceGoalGenerator(
        goal_tolerances=draw(goal_tolerances_strategy),
        elapsed_steps_factor=draw(elapsed_steps_factor_strategy),
        min_post_goal_success_steps=draw(min_post_goal_success_steps_strategy),
        x_percent_scale_factor=draw(x_percent_scale_factor_strategy),
        wait_growth_multiplier=draw(wait_growth_multiplier_strategy),
    )
