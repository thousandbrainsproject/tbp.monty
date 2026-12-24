# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from tbp.monty.cmp import Message
from tbp.monty.context import RuntimeContext

__all__ = ["MatchResult", "Matcher", "select_query_features"]


@dataclass(frozen=True)
class MatchResult[H]:
    """The outcome of matching one step's percepts."""

    hypotheses: H
    """The updated hypotheses."""

    possible_matches: list[str]
    """The graph IDs of the objects that are still possible."""

    telemetry: dict[str, Any] = field(default_factory=dict)
    """Telemetry of the update, by graph ID."""


class Matcher[H](Protocol):
    """Updates hypotheses based on new percepts.

    Learning modules differ in how they match percepts to the models in memory, and in
    the type of hypotheses, `H`, they need for it. A matcher captures that difference.

    The learning module owns the hypotheses. It passes them in on every call and stores
    the ones that are returned. A matcher receives anything else it depends on when
    constructed.
    """

    def match(
        self,
        ctx: RuntimeContext,
        percepts: Collection[Message],
        hypotheses: H,
        displacement: npt.NDArray[np.float64] | None,
    ) -> MatchResult[H]:
        """Update the hypotheses based on the percepts.

        Args:
            ctx: The runtime context.
            percepts: The new percepts to match against the hypotheses.
            hypotheses: The current hypotheses to be updated.
            displacement: The movement since the previous step, or None if the agent
                has not moved since the last reset.

        Returns:
            The updated hypotheses, and which objects are still possible.
        """
        ...


def select_query_features(
    percepts: Collection[Message], tolerances: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Select the features to query the models in memory with.

    These are the features with a tolerance, and always `pose_fully_defined`.

    TODO S: if keeping the dict format, move this function to Message class

    Args:
        percepts: The percepts to select features from.
        tolerances: The tolerance of each feature to select, by input channel.

    Returns:
        The selected features, by input channel.
    """
    query_features: dict[str, dict[str, Any]] = {}
    for percept in percepts:
        input_channel = percept.sender_id
        query_features[input_channel] = {}
        for feature in percept.morphological_features:
            # in evidence matching pose_vectors are always added to tolerances
            # since they are requires for matching.
            if feature in tolerances[input_channel] or feature == "pose_fully_defined":
                query_features[input_channel][feature] = percept.morphological_features[
                    feature
                ]
        for feature in percept.non_morphological_features:
            if feature in tolerances[input_channel]:
                query_features[input_channel][feature] = (
                    percept.non_morphological_features[feature]
                )

    return query_features
