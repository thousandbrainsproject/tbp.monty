# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.


import logging
import threading
import time
from collections.abc import Collection, Mapping
from typing import Any

import numpy as np
import numpy.typing as npt

from tbp.monty.cmp import Message
from tbp.monty.context import RuntimeContext
from tbp.monty.frameworks.models.evidence_matching.graph_memory import (
    EvidenceGraphMemory,
)
from tbp.monty.frameworks.models.evidence_matching.hypotheses import Hypotheses
from tbp.monty.frameworks.models.evidence_matching.hypotheses_updater import (
    HypothesesUpdater,
)
from tbp.monty.learning_modules.matcher import (
    Matcher,
    MatchResult,
    select_query_features,
)

__all__ = [
    "EvidenceMatcher",
    "InvalidEvidenceThresholdConfig",
    "evidence_for_each_graph",
    "threshold_possible_matches",
]

logger = logging.getLogger(__name__)


class InvalidEvidenceThresholdConfig(Exception):
    """Raised when the evidence threshold is invalid."""

    pass


def evidence_for_each_graph(
    graph_ids: list[str], hypotheses: Mapping[str, Hypotheses]
) -> tuple[list[str], npt.NDArray[np.float64]]:
    """Return maximum evidence count for a pose on each graph.

    Args:
        graph_ids: The ids of the graphs in memory.
        hypotheses: The hypotheses for each graph.

    Returns:
        The ids of the graphs with a non-empty hypothesis space and the
        maximum hypotheses evidence on each of them. When no graph has any
        hypotheses yet, returns `(["patch_off_object"], [0])`.
    """
    if not graph_ids or graph_ids[0] not in hypotheses:
        return ["patch_off_object"], np.array([0])

    available_graph_ids = []
    available_graph_evidences = []
    for graph_id in graph_ids:
        evidence = hypotheses[graph_id].evidence
        if len(evidence):
            available_graph_ids.append(graph_id)
            available_graph_evidences.append(np.max(evidence))

    return available_graph_ids, np.array(available_graph_evidences)


def evidence_update_threshold(
    evidence_threshold_config: float | str,
    x_percent_threshold: float | str,
    max_global_evidence: float,
    evidence_all_channels: np.ndarray,
) -> float:
    """Determine how much evidence a hypothesis should have to be updated.

    Args:
        evidence_threshold_config: The heuristic for deciding which
            hypotheses should be updated.
        x_percent_threshold: The x_percent value to use for deciding
            on the `evidence_update_threshold` when the `x_percent_threshold` is
            used as a heuristic.
        max_global_evidence: Highest evidence of all hypotheses (i.e.,
            current mlh evidence),
        evidence_all_channels: Evidence values for all hypotheses.

    Returns:
        The evidence update threshold.

    Note:
        The logic of `evidence_threshold_config="all"` can be optimized by
        bypassing the `np.min` function here and bypassing the indexing of
        `np.where` function in the displacer. We want to update all the existing
        hypotheses, therefore there is no need to find the specific indices for
        them in the hypotheses space.

    Raises:
        InvalidEvidenceThresholdConfig: If `evidence_threshold_config` is
            not in the allowed values
    """
    # Return 0 for the threshold if there are no evidence scores
    if evidence_all_channels.size == 0:
        return 0.0

    if isinstance(evidence_threshold_config, (int, float)):
        return evidence_threshold_config

    if evidence_threshold_config == "mean":
        return np.mean(evidence_all_channels)

    if evidence_threshold_config == "median":
        return np.median(evidence_all_channels)

    if isinstance(
        evidence_threshold_config, str
    ) and evidence_threshold_config.endswith("%"):
        percentage_str = evidence_threshold_config.strip("%")
        percentage = float(percentage_str)
        assert percentage >= 0 and percentage <= 100, (
            "Percentage must be between 0 and 100"
        )
        x_percent_of_max = max_global_evidence * (percentage / 100)
        return max_global_evidence - x_percent_of_max

    if evidence_threshold_config == "x_percent_threshold":
        x_percent_of_max = max_global_evidence / 100 * float(x_percent_threshold)
        return max_global_evidence - x_percent_of_max

    if evidence_threshold_config == "all":
        return np.min(evidence_all_channels)

    raise InvalidEvidenceThresholdConfig(
        "evidence_threshold_config not in "
        "[int, float, '[int]%', 'mean', "
        "'median', 'all', 'x_percent_threshold']"
    )


def threshold_possible_matches(
    graph_ids: list[str],
    hypotheses: Mapping[str, Hypotheses],
    x_percent_threshold: float,
    x_percent_scale_factor: float = 1.0,
) -> list[str]:
    """Return possible matches based on evidence threshold.

    Args:
        graph_ids: The ids of the graphs in memory.
        hypotheses: The hypotheses for each graph.
        x_percent_threshold: Graphs whose highest evidence is within this percentage of
            the highest evidence of all graphs are possible matches.
        x_percent_scale_factor: Scales `x_percent_threshold`. Should be bounded 0:1.0

    Returns:
        The possible matches.
    """
    if len(graph_ids) == 0:
        logger.info("no objects in memory yet.")
        return []

    available_graph_ids, graph_evidences = evidence_for_each_graph(
        graph_ids, hypotheses
    )

    if len(available_graph_ids) == 0:
        logger.info("All hypothesis spaces are empty. No possible matches.")
        return []

    mean_ge = np.mean(graph_evidences)
    max_ge = np.max(graph_evidences)
    std_ge = np.std(graph_evidences)

    if (std_ge > 0.1) or (max_ge < 0):
        # If all evidences are below 0, return no possible objects
        x_percent_of_max = max_ge / 100 * x_percent_threshold * x_percent_scale_factor
        th = max_ge - x_percent_of_max if max_ge > 0 else 0
        pm = [available_graph_ids[i] for i, ge in enumerate(graph_evidences) if ge > th]
        logger.debug(f"evidences for each object: {graph_evidences}")
        logger.debug(
            f"mean evidence: {np.round(mean_ge, 3)}, std: {np.round(std_ge, 3)}"
            f" -> th={th}"
        )
    elif len(graph_ids) == 1:
        # Making it a bit more explicit what happens if we only have one graph
        # in memory. In this case we basically recognize the object if the evidence
        # is > object_evidence_threshold and we have resolved a pose.
        # NOTE: This may not be the best way to handle this and can cause problems
        # when learning from scratch.
        # TODO: Figure out a better way to deal with incomplete and few objects in
        # memory
        pm = [available_graph_ids[i] for i, ge in enumerate(graph_evidences) if ge >= 0]
    else:  # objects are about equally likely
        pm = available_graph_ids
    return pm


class EvidenceMatcher(Matcher[dict[str, Hypotheses]]):
    """Updates the evidence for the hypotheses of every object in memory.

    Hypotheses are stored by graph ID.
    """

    _graph_memory: EvidenceGraphMemory
    _hypotheses_updater: HypothesesUpdater
    _tolerances: dict[str, dict[str, Any]]
    _evidence_threshold_config: float | str
    _x_percent_threshold: float
    _use_multithreading: bool

    def __init__(
        self,
        graph_memory: EvidenceGraphMemory,
        hypotheses_updater: HypothesesUpdater,
        tolerances: dict[str, dict[str, Any]],
        evidence_threshold_config: float | str,
        x_percent_threshold: float,
        use_multithreading: bool,
    ) -> None:
        """Initialize the matcher.

        Args:
            graph_memory: The graph memory with the objects to match.
            hypotheses_updater: Updates the hypotheses of a single object.
            tolerances: How much can each observed feature deviate from the stored
                features to still be considered a match. Only features with a tolerance
                are used.
            evidence_threshold_config: How to decide which hypotheses should be updated.
                See `evidence_update_threshold`.
            x_percent_threshold: Objects whose highest evidence is within this
                percentage of the most likely object's evidence are possible matches.
                Also used when `evidence_threshold_config` is "x_percent_threshold".
            use_multithreading: Whether to update different objects in parallel. Can be
                turned off for debugging.
        """
        super().__init__()
        self._graph_memory = graph_memory
        self._hypotheses_updater = hypotheses_updater
        self._tolerances = tolerances
        self._evidence_threshold_config = evidence_threshold_config
        self._x_percent_threshold = x_percent_threshold
        self._use_multithreading = use_multithreading

    def match(
        self,
        ctx: RuntimeContext,  # noqa: ARG002
        percepts: Collection[Message],
        hypotheses: dict[str, Hypotheses],
        displacement: npt.NDArray[np.float64] | None,
    ) -> MatchResult[dict[str, Hypotheses]]:
        features = select_query_features(percepts, self._tolerances)
        logger.debug(f"query: {[features, displacement]}")

        max_global_evidence = max(
            (np.max(hyp.evidence) for hyp in hypotheses.values() if hyp.count),
            default=0.0,
        )
        graph_ids = self._graph_memory.get_memory_ids()
        # Graphs without hypotheses start with an empty hypothesis space
        updated = {
            graph_id: hypotheses.get(graph_id, Hypotheses.empty())
            for graph_id in graph_ids
        }
        telemetry: dict[str, Any] = {}
        with self._hypotheses_updater:
            thread_list: list[threading.Thread] = []
            for graph_id in graph_ids:
                args = (
                    features,
                    displacement,
                    graph_id,
                    max_global_evidence,
                    updated,
                    telemetry,
                )
                if self._use_multithreading:
                    # Assign separate thread on same CPU to each objects update.
                    # Since the updates of different objects are independent of each
                    # other we can do this.
                    t = threading.Thread(target=self._update_evidence, args=args)
                    thread_list.append(t)
                else:
                    self._update_evidence(*args)
            # TODO: deal with keyboard interrupt
            for thread in thread_list:
                thread.start()
            for thread in thread_list:
                thread.join()
        return MatchResult(
            hypotheses=updated,
            possible_matches=threshold_possible_matches(
                graph_ids, updated, self._x_percent_threshold
            ),
            telemetry=telemetry,
        )

    def _update_evidence(
        self,
        features: dict[str, dict[str, Any]],
        displacement: npt.NDArray[np.float64] | None,
        graph_id: str,
        max_global_evidence: float,
        hypotheses: dict[str, Hypotheses],
        telemetry: dict[str, Any],
    ) -> None:
        """Update evidence based on sensor displacement and sensed features.

        Updates the hypothesis space of one object. This includes displacing the
        hypotheses possible locations, as well as updating their evidence scores. This
        process is repeated for each input channel in the graph.

        Args:
            features: input features
            displacement: displacement between the current and previous input.
            graph_id: identifier of the graph being updated
            max_global_evidence: highest evidence of all hypotheses before the update.
            hypotheses: the hypotheses. The ones of the graph are updated.
            telemetry: receives the telemetry of the update.
        """
        start_time = time.time()

        update_threshold = evidence_update_threshold(
            self._evidence_threshold_config,
            self._x_percent_threshold,
            max_global_evidence=max_global_evidence,
            evidence_all_channels=hypotheses[graph_id].evidence,
        )

        displaced_hypotheses = self._hypotheses_updater.displace_hypotheses(
            hypotheses[graph_id], displacement, graph_id
        )
        hypotheses_update, hypotheses_update_telemetry = (
            self._hypotheses_updater.update_evidence(
                hypotheses=displaced_hypotheses,
                features=features,
                graph_id=graph_id,
                evidence_update_threshold=update_threshold,
            )
        )

        if hypotheses_update_telemetry is not None:
            telemetry[graph_id] = hypotheses_update_telemetry

        if hypotheses_update is not None:
            hypotheses[graph_id] = hypotheses_update

        end_time = time.time()

        logger_msg = (
            f"evidence update for {graph_id} took "
            f"{np.round(end_time - start_time, 2)} seconds."
        )
        graph_evidence = hypotheses[graph_id].evidence
        if len(graph_evidence):
            assert not np.isnan(np.max(graph_evidence)), "evidence contains NaN."
            logger_msg += f" New max evidence: {np.round(np.max(graph_evidence), 3)}"
        logger.debug(logger_msg)
