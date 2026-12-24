# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.


import logging
from collections.abc import Collection
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

import numpy as np
import numpy.typing as npt

from tbp.monty.cmp import Message
from tbp.monty.context import RuntimeContext
from tbp.monty.frameworks.models.object_model import GraphObjectModel
from tbp.monty.frameworks.utils.graph_matching_utils import is_in_ranges
from tbp.monty.frameworks.utils.sensor_processing import point_pair_features
from tbp.monty.learning_modules.matcher import Matcher, MatchResult

__all__ = [
    "DisplacementHypotheses",
    "DisplacementMatchAttribute",
    "DisplacementMatcher",
]


logger = logging.getLogger(__name__)


class DisplacementMatchAttribute(Enum):
    DISPLACEMENT = "displacement"
    PPF = "PPF"


@dataclass(frozen=True)
class DisplacementHypotheses:
    """Paths through the stored graphs that are consistent with what was sensed.

    All dictionaries have graph IDs as keys. Paths are sequences of node IDs.
    """

    possible_matches: dict[str, dict[str, GraphObjectModel]]
    """Models of the objects that are still possible, by input channel."""

    possible_paths: dict[str, Any]
    """Paths that are consistent with the displacements so far."""

    next_possible_paths: dict[str, Any]
    """The possible paths, each extended by one more edge."""

    scale_factors: dict[str, Any]
    """Length by which to scale the displacements along each next possible path."""

    first_displacement_len: float | None = None
    """Length of the first sensed displacement, if relative lengths are used."""

    previous_normal: npt.NDArray[np.float64] | None = None
    """Surface normal at the previous step to the displacements stored in graphs."""


class DisplacementMatcher(Matcher[DisplacementHypotheses]):
    """Matches sensed displacements to the displacements stored in graphs."""

    _match_attribute: DisplacementMatchAttribute | None
    _tolerance: float | npt.NDArray[np.float64]
    _use_relative_len: bool

    def __init__(
        self,
        match_attribute: DisplacementMatchAttribute | None,
        tolerance: float | npt.NDArray[np.float64],
        use_relative_len: bool,
    ) -> None:
        """Initialize the matcher.

        Args:
            match_attribute: Which displacement to use for matching.
            tolerance: How close does an observed displacement have to be to a
                stored displacement to be considered a match.
            use_relative_len: Whether to scale the displacements to achieve scale
                invariance. Only possible when using PPF.
        """
        super().__init__()
        self._match_attribute = match_attribute
        self._tolerance = tolerance
        self._use_relative_len = use_relative_len

    def match(
        self,
        ctx: RuntimeContext,  # noqa: ARG002
        percepts: Collection[Message],
        hypotheses: DisplacementHypotheses,
        displacement: npt.NDArray[np.float64] | None,
    ) -> MatchResult[DisplacementHypotheses]:
        """Use the current percepts to narrow down the possible matches.

        This is framed as a prediction problem. We take the current observation
        as a query and try to predict whether after the displacement we will still be
        on the object. In the next step we could also predict the feature we sense
        next. The prediction is then compared with the actual observation. If there is
        a prediction error, then we remove the object from the possible matches.

        Args:
            ctx: The runtime context.
            percepts: The percepts to match.
            hypotheses: The hypotheses to update.
            displacement: The movement since the previous step, or None if the agent
                has not moved yet. The possible matches do not change if it has not.

        Returns:
            The updated hypotheses and which objects are still possible.
        """
        percept = next(iter(percepts))
        normal = (
            percept.surface_normal()
            if self._match_attribute is DisplacementMatchAttribute.PPF
            else None
        )
        if displacement is None:
            return MatchResult(
                replace(hypotheses, previous_normal=normal),
                list(hypotheses.possible_matches),
            )

        first_displacement_len = hypotheses.first_displacement_len
        match self._match_attribute:
            case DisplacementMatchAttribute.DISPLACEMENT:
                query = displacement
            case DisplacementMatchAttribute.PPF:
                previous_normal = hypotheses.previous_normal
                assert previous_normal is not None and normal is not None, (
                    "Should have matched a previous step if the agent has moved"
                )
                query = point_pair_features(
                    np.zeros(3), displacement, previous_normal, normal
                )
                if self._use_relative_len:
                    if first_displacement_len is None:
                        first_displacement_len = query[0]
                    query[0] = query[0] / first_displacement_len

        logger.debug(f"query: {query}")

        updated = DisplacementHypotheses(
            possible_matches=dict(hypotheses.possible_matches),
            possible_paths=dict(hypotheses.possible_paths),
            next_possible_paths=dict(hypotheses.next_possible_paths),
            scale_factors=dict(hypotheses.scale_factors),
            first_displacement_len=first_displacement_len,
            previous_normal=normal,
        )
        # This is just whether we are on the object or not here.
        target = bool(percept.get_on_object())
        for graph_id in hypotheses.possible_matches:
            prediction = self._predict_using_displacements(query, graph_id, updated)
            if prediction != target:
                updated.possible_matches.pop(graph_id)

        return MatchResult(updated, list(updated.possible_matches))

    def _predict_using_displacements(
        self,
        displacement: npt.NDArray[np.float64],
        graph_id: str,
        hypotheses: DisplacementHypotheses,
    ) -> bool:
        """Predict whether we will still be on the object given a displacement.

        Takes a displacement as input (the last action that was performed) and checks
        for a specific object in memory whether the displacement could end up on one of
        its nodes given the current possible nodes after the past series of
        displacements.

        Args:
            displacement: Displacement of the last action. Will be compared to
                displacements between nodes of a graph.
            graph_id: ID of the graph which is used to make predictions.
            hypotheses: The hypotheses. The paths and scale factors of the graph are
                updated.

        Returns:
            Whether the displacement is on the object.
        """
        # TODO: Due to the use of node IDs as path start IDs, it's a bit tricky to use
        # multiple input channels, and it is uncertain if it is worth the time
        # investment at the moment since we don't actively use this LM. So for now we
        # just take the first input channel here.
        graph = next(iter(hypotheses.possible_matches[graph_id].values()))
        displacement_plus_tolerance = np.stack(
            [displacement - self._tolerance, displacement + self._tolerance], axis=1
        )
        new_possible_paths = []
        current_possible_paths = []
        path_scale_factors = []
        for path_id, path in enumerate(hypotheses.next_possible_paths[graph_id]):
            previous_node = path[-2]
            current_node = path[-1]

            edge_id = graph.edge_index_between(previous_node, current_node)
            node_displacement = graph.edge_attr[edge_id].copy()

            if self._use_relative_len:
                node_displacement[0] = (
                    node_displacement[0] / hypotheses.scale_factors[graph_id][path_id]
                )

            if is_in_ranges(node_displacement, displacement_plus_tolerance):
                current_possible_paths.append(path)
                edges_of_node = np.where(graph.edge_index[0] == current_node)[0]
                next_nodes = graph.edge_index[1][edges_of_node]

                for next_node in next_nodes:
                    new_possible_paths.append(np.append(path, int(next_node)))
                    path_scale_factors.append(
                        hypotheses.scale_factors[graph_id][path_id]
                    )

        hypotheses.possible_paths[graph_id] = current_possible_paths
        hypotheses.next_possible_paths[graph_id] = new_possible_paths
        hypotheses.scale_factors[graph_id] = path_scale_factors

        return len(current_possible_paths) > 0
