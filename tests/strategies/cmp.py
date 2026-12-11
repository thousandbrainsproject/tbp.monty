# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from tbp.monty.cmp import AttentionRegion, Goal, Location, Message
from tests.strategies.arrays import float_array_n_by_3


@st.composite
def location(
    draw: st.DrawFn,
    location_strategy: st.SearchStrategy[npt.NDArray[np.float64]] | None = None,
    sender_id_strategy: st.SearchStrategy[str] | None = None,
) -> Location:
    if location_strategy is None:
        location_strategy = st.just(np.zeros(3, dtype=np.float64))

    if sender_id_strategy is None:
        sender_id_strategy = st.just("")

    return Location(
        location=draw(location_strategy),
        sender_id=draw(sender_id_strategy),
    )


@st.composite
def locations(
    draw: st.DrawFn,
    location_strategy: st.SearchStrategy[npt.NDArray[np.float64]] | None = None,
    sender_id_strategy: st.SearchStrategy[str] | None = None,
    min_locations: int = 0,
) -> list[Location]:
    return draw(
        st.lists(
            location(
                location_strategy=location_strategy,
                sender_id_strategy=sender_id_strategy,
            ),
            min_size=min_locations,
        ),
    )


@st.composite
def message(
    draw: st.DrawFn,
    location_strategy: st.SearchStrategy[npt.NDArray[np.float64] | None] | None = None,
    morphological_features_strategy: st.SearchStrategy[dict[str, Any]] | None = None,
    non_morphological_features_strategy: st.SearchStrategy[dict[str, Any]]
    | None = None,
    confidence_strategy: st.SearchStrategy[float] | None = None,
    pass_message_strategy: st.SearchStrategy[bool] | None = None,
    sender_id_strategy: st.SearchStrategy[str] | None = None,
    sender_type_strategy: st.SearchStrategy[Literal["LM", "SM"]] | None = None,
    process_features_in_lm_strategy: st.SearchStrategy[bool] | None = None,
) -> Message:
    if location_strategy is None:
        location_strategy = st.just(None)

    if morphological_features_strategy is None:
        morphological_features_strategy = st.just({})

    if non_morphological_features_strategy is None:
        non_morphological_features_strategy = st.just({})

    if confidence_strategy is None:
        confidence_strategy = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)

    if pass_message_strategy is None:
        pass_message_strategy = st.booleans()

    if sender_id_strategy is None:
        sender_id_strategy = st.just("")

    if sender_type_strategy is None:
        sender_type_strategy = st.one_of(st.just("LM"), st.just("SM"))

    if process_features_in_lm_strategy is None:
        process_features_in_lm_strategy = st.booleans()

    return Message(
        location=draw(location_strategy),
        morphological_features=draw(morphological_features_strategy),
        non_morphological_features=draw(non_morphological_features_strategy),
        confidence=draw(confidence_strategy),
        pass_message=draw(pass_message_strategy),
        sender_id=draw(sender_id_strategy),
        sender_type=draw(sender_type_strategy),
        process_features_in_lm=draw(process_features_in_lm_strategy),
    )


@st.composite
def messages(
    draw: st.DrawFn,
    location_strategy: st.SearchStrategy[npt.NDArray[np.float64] | None] | None = None,
    morphological_features_strategy: st.SearchStrategy[dict[str, Any]] | None = None,
    non_morphological_features_strategy: st.SearchStrategy[dict[str, Any]]
    | None = None,
    confidence_strategy: st.SearchStrategy[float] | None = None,
    pass_message_strategy: st.SearchStrategy[bool] | None = None,
    sender_id_strategy: st.SearchStrategy[str] | None = None,
    sender_type_strategy: st.SearchStrategy[Literal["LM", "SM"]] | None = None,
    process_features_in_lm_strategy: st.SearchStrategy[bool] | None = None,
    min_messages: int = 0,
) -> list[Message]:
    return draw(
        st.lists(
            message(
                location_strategy=location_strategy,
                morphological_features_strategy=morphological_features_strategy,
                non_morphological_features_strategy=non_morphological_features_strategy,
                confidence_strategy=confidence_strategy,
                pass_message_strategy=pass_message_strategy,
                sender_id_strategy=sender_id_strategy,
                sender_type_strategy=sender_type_strategy,
                process_features_in_lm_strategy=process_features_in_lm_strategy,
            ),
            min_size=min_messages,
        )
    )


@st.composite
def goal(
    draw: st.DrawFn,
    location_strategy: st.SearchStrategy[npt.NDArray[np.float64] | None] | None = None,
    morphological_features_strategy: st.SearchStrategy[dict[str, Any] | None]
    | None = None,
    non_morphological_features_strategy: st.SearchStrategy[dict[str, Any] | None]
    | None = None,
    confidence_strategy: st.SearchStrategy[float] | None = None,
    pass_message_strategy: st.SearchStrategy[bool] | None = None,
    sender_id_strategy: st.SearchStrategy[str] | None = None,
    sender_type_strategy: st.SearchStrategy[str] | None = None,
    process_features_in_lm_strategy: st.SearchStrategy[bool] | None = None,
    goal_tolerances_strategy: st.SearchStrategy[dict[str, Any] | None] | None = None,
    info_strategy: st.SearchStrategy[dict[str, Any] | None] | None = None,
) -> Goal:
    if location_strategy is None:
        location_strategy = st.just(None)

    if morphological_features_strategy is None:
        morphological_features_strategy = st.just(None)

    if non_morphological_features_strategy is None:
        non_morphological_features_strategy = st.just(None)

    if confidence_strategy is None:
        confidence_strategy = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)

    if pass_message_strategy is None:
        pass_message_strategy = st.booleans()

    if sender_id_strategy is None:
        sender_id_strategy = st.just("")

    if sender_type_strategy is None:
        sender_type_strategy = st.one_of(st.just("GSG"), st.just("SM"))

    if process_features_in_lm_strategy is None:
        process_features_in_lm_strategy = st.booleans()

    if goal_tolerances_strategy is None:
        goal_tolerances_strategy = st.just(None)

    if info_strategy is None:
        info_strategy = st.just(None)

    return Goal(
        location=draw(location_strategy),
        morphological_features=draw(morphological_features_strategy),
        non_morphological_features=draw(non_morphological_features_strategy),
        confidence=draw(confidence_strategy),
        pass_message=draw(pass_message_strategy),
        sender_id=draw(sender_id_strategy),
        sender_type=draw(sender_type_strategy),
        process_features_in_lm=draw(process_features_in_lm_strategy),
        goal_tolerances=draw(goal_tolerances_strategy),
        info=draw(info_strategy),
    )


@st.composite
def goals(
    draw: st.DrawFn,
    location_strategy: st.SearchStrategy[npt.NDArray[np.float64] | None] | None = None,
    morphological_features_strategy: st.SearchStrategy[dict[str, Any] | None]
    | None = None,
    non_morphological_features_strategy: st.SearchStrategy[dict[str, Any] | None]
    | None = None,
    confidence_strategy: st.SearchStrategy[float] | None = None,
    pass_message_strategy: st.SearchStrategy[bool] | None = None,
    sender_id_strategy: st.SearchStrategy[str] | None = None,
    sender_type_strategy: st.SearchStrategy[str] | None = None,
    process_features_in_lm_strategy: st.SearchStrategy[bool] | None = None,
    goal_tolerances_strategy: st.SearchStrategy[dict[str, Any] | None] | None = None,
    info_strategy: st.SearchStrategy[dict[str, Any] | None] | None = None,
    min_goals: int = 0,
) -> list[Goal]:
    return draw(
        st.lists(
            goal(
                location_strategy=location_strategy,
                morphological_features_strategy=morphological_features_strategy,
                non_morphological_features_strategy=non_morphological_features_strategy,
                confidence_strategy=confidence_strategy,
                pass_message_strategy=pass_message_strategy,
                sender_id_strategy=sender_id_strategy,
                sender_type_strategy=sender_type_strategy,
                process_features_in_lm_strategy=process_features_in_lm_strategy,
                goal_tolerances_strategy=goal_tolerances_strategy,
                info_strategy=info_strategy,
            ),
            min_size=min_goals,
        )
    )


@st.composite
def goals_at(
    draw: st.DrawFn,
    locations: list[npt.NDArray[np.float64]],
) -> list[Goal]:
    out = []
    for location in locations:
        out.append(
            draw(
                goal(
                    location_strategy=st.just(location),
                )
            )
        )
    return out


@st.composite
def attention_region(draw: st.DrawFn) -> AttentionRegion:
    """Returns an AttentionRegion with valid locations and weights."""
    locations = draw(float_array_n_by_3())
    weights = draw(
        arrays(
            dtype=np.float64,
            shape=st.tuples(st.just(locations.shape[0])),
            elements=st.floats(allow_nan=False, allow_infinity=False),
            fill=st.just(0.0),
        )
    )
    return AttentionRegion(locations=locations, weights=weights)


@st.composite
def attention_regions(draw: st.DrawFn) -> list[AttentionRegion]:
    """Returns a list of AttentionRegions with valid locations and weights."""
    return draw(st.lists(attention_region(), min_size=0, max_size=10))
