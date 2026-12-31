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
import numpy.typing as npt
from hypothesis import strategies as st

from tbp.monty.frameworks.models.evidence_matching.hypotheses_updater import (
    DefaultHypothesesUpdater,
    HypothesesUpdater,
)
from tbp.monty.frameworks.models.evidence_matching.learning_module import (
    EvidenceGraphLM,
)
from tbp.monty.frameworks.models.goal_generation import EvidenceGoalGenerator
from tests.strategies.goal_generators import evidence_goal_generator


@st.composite
def learning_module_id(draw: st.DrawFn) -> str:
    return draw(st.text())


@st.composite
def evidence_graph_learning_module(  # ruff:ignore[complex-structure]
    draw: st.DrawFn,
    max_match_distance_strategy: st.SearchStrategy[float] | None = None,
    tolerances_strategy: st.SearchStrategy[dict[str, dict[str, Any]]] | None = None,
    feature_weights_strategy: st.SearchStrategy[dict[str, npt.NDArray[np.float64]]]
    | None = None,
    feature_evidence_increment_strategy: st.SearchStrategy[int] | None = None,
    evidence_threshold_config_strategy: st.SearchStrategy[float | str] | None = None,
    vote_evidence_threshold_strategy: st.SearchStrategy[float] | None = None,
    past_weight_strategy: st.SearchStrategy[float] | None = None,
    present_weight_strategy: st.SearchStrategy[float] | None = None,
    vote_weight_strategy: st.SearchStrategy[float] | None = None,
    object_evidence_threshold_strategy: st.SearchStrategy[int] | None = None,
    x_percent_threshold_strategy: st.SearchStrategy[int] | None = None,
    path_similarity_threshold_strategy: st.SearchStrategy[float] | None = None,
    pose_similarity_threshold_strategy: st.SearchStrategy[float] | None = None,
    required_symmetry_evidence_strategy: st.SearchStrategy[int] | None = None,
    max_graph_size_strategy: st.SearchStrategy[float] | None = None,
    max_nodes_per_graph_strategy: st.SearchStrategy[int] | None = None,
    num_model_voxels_per_dim_strategy: st.SearchStrategy[int] | None = None,
    use_multithreading_strategy: st.SearchStrategy[bool] | None = None,
    gsg_strategy: st.SearchStrategy[EvidenceGoalGenerator | None] | None = None,
    hypotheses_updater_class_strategy: st.SearchStrategy[type[HypothesesUpdater]]
    | None = None,
    hypotheses_updater_args_strategy: st.SearchStrategy[dict[str, Any] | None]
    | None = None,
) -> EvidenceGraphLM:
    if max_match_distance_strategy is None:
        max_match_distance_strategy = st.floats(min_value=0.0)

    if tolerances_strategy is None:
        tolerances_strategy = st.just({})

    if feature_weights_strategy is None:
        feature_weights_strategy = st.just({})

    if feature_evidence_increment_strategy is None:
        feature_evidence_increment_strategy = st.integers(min_value=0)

    if evidence_threshold_config_strategy is None:
        evidence_threshold_config_strategy = st.one_of(
            st.integers(min_value=0),
            st.floats(min_value=0.0),
            st.just(f"{draw(st.integers(min_value=0, max_value=100))}%"),
            st.just("mean"),
            st.just("median"),
            st.just("all"),
            st.just("x_percent_threshold"),
        )

    if vote_evidence_threshold_strategy is None:
        vote_evidence_threshold_strategy = st.floats(min_value=-1.0, max_value=1.0)

    if past_weight_strategy is None and present_weight_strategy is None:
        past_weight_ = draw(st.floats(min_value=0.0, max_value=1.0))
        past_weight, present_weight = draw(
            st.one_of(
                # uncorrelated
                st.tuples(
                    st.floats(min_value=0.0, max_value=1.0),
                    st.floats(min_value=0.0, max_value=1.0),
                ),
                # add up to 1
                st.just((past_weight_, 1 - past_weight_)),
            )
        )
        past_weight_strategy = st.just(past_weight)
        present_weight_strategy = st.just(present_weight)

    if past_weight_strategy is None:
        past_weight_strategy = st.floats(min_value=0.0, max_value=1.0)

    if present_weight_strategy is None:
        present_weight_strategy = st.floats(min_value=0.0, max_value=1.0)

    if vote_weight_strategy is None:
        vote_weight_strategy = st.floats(min_value=0.0, max_value=1.0)

    if object_evidence_threshold_strategy is None:
        object_evidence_threshold_strategy = st.integers(min_value=0)

    if x_percent_threshold_strategy is None:
        x_percent_threshold_strategy = st.integers(min_value=0, max_value=100)

    if path_similarity_threshold_strategy is None:
        path_similarity_threshold_strategy = st.floats(min_value=0.0)

    if pose_similarity_threshold_strategy is None:
        pose_similarity_threshold_strategy = st.floats(min_value=0.0, max_value=6.29)

    if required_symmetry_evidence_strategy is None:
        required_symmetry_evidence_strategy = st.integers(min_value=0)

    if max_graph_size_strategy is None:
        max_graph_size_strategy = st.floats(min_value=0.0)

    if max_nodes_per_graph_strategy is None:
        max_nodes_per_graph_strategy = st.integers(min_value=0)

    if num_model_voxels_per_dim_strategy is None:
        num_model_voxels_per_dim_strategy = st.integers(min_value=0)

    if use_multithreading_strategy is None:
        use_multithreading_strategy = st.booleans()

    if gsg_strategy is None:
        gsg_strategy = st.one_of(st.none(), evidence_goal_generator())

    if hypotheses_updater_class_strategy is None:
        hypotheses_updater_class_strategy = st.just(DefaultHypothesesUpdater)

    if hypotheses_updater_args_strategy is None:
        hypotheses_updater_args_strategy = st.none()

    return EvidenceGraphLM(
        max_match_distance=draw(max_match_distance_strategy),
        tolerances=draw(tolerances_strategy),
        feature_weights=draw(feature_weights_strategy),
        feature_evidence_increment=draw(feature_evidence_increment_strategy),
        evidence_threshold_config=draw(evidence_threshold_config_strategy),
        vote_evidence_threshold=draw(vote_evidence_threshold_strategy),
        past_weight=draw(past_weight_strategy),
        present_weight=draw(present_weight_strategy),
        vote_weight=draw(vote_weight_strategy),
        object_evidence_threshold=draw(object_evidence_threshold_strategy),
        x_percent_threshold=draw(x_percent_threshold_strategy),
        path_similarity_threshold=draw(path_similarity_threshold_strategy),
        pose_similarity_threshold=draw(pose_similarity_threshold_strategy),
        required_symmetry_evidence=draw(required_symmetry_evidence_strategy),
        max_graph_size=draw(max_graph_size_strategy),
        max_nodes_per_graph=draw(max_nodes_per_graph_strategy),
        num_model_voxels_per_dim=draw(num_model_voxels_per_dim_strategy),
        use_multithreading=draw(use_multithreading_strategy),
        gsg=draw(gsg_strategy),
        hypotheses_updater_class=draw(hypotheses_updater_class_strategy),
        hypotheses_updater_args=draw(hypotheses_updater_args_strategy),
    )
