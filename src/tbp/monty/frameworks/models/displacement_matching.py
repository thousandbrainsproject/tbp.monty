# Copyright 2025-2026 Thousand Brains Project
# Copyright 2022-2024 Numenta Inc.
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.


import logging
from typing import Any

import numpy as np
import numpy.typing as npt

from tbp.monty.frameworks.models.graph_matching import GraphLM, GraphMemory
from tbp.monty.frameworks.models.object_model import GraphObjectModel
from tbp.monty.geometry import Rotation
from tbp.monty.learning_modules.matcher import Matcher
from tbp.monty.learning_modules.matchers.displacement import (
    DisplacementHypotheses,
    DisplacementMatchAttribute,
    DisplacementMatcher,
)
from tbp.monty.memento import Memento

__all__ = ["DisplacementGraphLM", "DisplacementGraphMemory"]

logger = logging.getLogger(__name__)


class DisplacementGraphLM(GraphLM):
    """Learning module that uses displacement stored in graphs to recognize objects."""

    first_displacement_len: float | None
    previous_normal: npt.NDArray[np.float64] | None

    _matcher: Matcher[DisplacementHypotheses]

    def __init__(
        self,
        k=None,
        match_attribute=None,
        tolerance=0.001,
        use_relative_len=False,
        graph_delta_thresholds=None,
        matcher_class: type[Matcher[DisplacementHypotheses]] = DisplacementMatcher,
        matcher_args: dict[str, Any] | None = None,
    ) -> None:
        """Initialize Learning Module.

        Args:
            k: How many nearest neighbors should nodes in graphs connect to.
            match_attribute: Which displacement to use for matching.
                Should be in ['displacement', 'PPF'].
            tolerance: How close does an observed displacement have to be to a
                stored displacement to be considered a match. Defaults to 0.001
            use_relative_len: Whether to scale the displacements to achieve scale
                invariance. Only possible when using PPF.
            graph_delta_thresholds: Thresholds used to compare nodes in the graphs
                being learned, and thereby whether to include a new point or not. By
                default, we only consider the distance between points, using a threshold
                of 0.001 (determined in remove_close_points). Can also specify
                thresholds based on e.g. surface normal angle difference, or principal
                curvature magnitude difference.
            matcher_class: The type of matcher to associate with the LM.
            matcher_args: Dictionary of configuration parameters for the matcher.
        """
        super().__init__()
        self.graph_memory = DisplacementGraphMemory(
            graph_delta_thresholds=graph_delta_thresholds,
            k=k,
            match_attribute=match_attribute,
        )

        self.match_attribute = match_attribute
        self.tolerance = tolerance
        self.use_relative_len = use_relative_len
        # Every Matcher gets at least the following arguments because they are either
        # constructed or edited in the constructor, or they are shared with the
        # learning module.
        # TODO: Initialize with Hydra instead and pass in the Matcher
        matcher_args = dict(matcher_args) if matcher_args is not None else {}
        matcher_args.update(
            match_attribute=(
                None
                if match_attribute is None
                else DisplacementMatchAttribute(match_attribute)
            ),
            tolerance=tolerance,
            use_relative_len=use_relative_len,
        )
        self._matcher = matcher_class(**matcher_args)

    def init_from_ltm(self) -> None:
        (
            self.possible_matches,
            self.possible_paths,
            self.next_possible_paths,
            self.scale_factors,
        ) = self.graph_memory.get_initial_hypotheses()
        self.first_displacement_len = None
        self.previous_normal = None

    def get_unique_pose_if_available(self, object_id):
        """Compute (location, rotation, scale) of object.

        If we are sure about where on the object we are compare the sensed
        displacements to the observed displacements to calculate the pose, else
        return None.

        Returns:
            The pose and scale of the object.
        """
        pose_and_scale = None
        possible_paths = self.get_possible_paths()[object_id]

        # If multiple paths are possible, return None
        if len(possible_paths) == 1:
            # TODO H: Do we want to clean up all this first channel stuff
            # in the old LMs?
            first_channel = self.buffer.get_first_sensory_input_channel()
            detected_path = possible_paths[0]
            # get locations in model RF for nodes (int IDs) in the detected path
            detected_path_locs = self.graph_memory.get_locations_in_graph(
                object_id, input_channel=first_channel
            )[detected_path]
            # The location in object RF where the sensor is right now will be the last
            # on in the detected path
            current_model_loc = detected_path_locs[-1]
            model_displacements = np.array(
                [
                    np.array(detected_path_locs[i + 1] - detected_path_locs[i])
                    for i in range(len(detected_path_locs) - 1)
                ]
            )
            r_euler, _, r = self.get_object_rotation(
                sensed_displacements=np.array(self.buffer.displacements[1:]),
                model_displacements=model_displacements,
                get_reverse_r=False,
            )
            # If r_euler is not None, we have a unique rotation
            if r_euler is not None:
                self.detected_rotation_r = r
                scale = self.get_object_scale(
                    np.array(self.buffer.nth_displacement(1)),
                    model_displacements[0],
                )
                pose_and_scale = np.concatenate([current_model_loc, r_euler, [scale]])
                self.detected_pose = pose_and_scale
                lm_episode_stats = {
                    "detected_path": detected_path,
                    "detected_location_on_model": current_model_loc,
                    "detected_location_rel_body": self.buffer.current_location(),
                    "detected_rotation": r_euler,
                    "detected_rotation_quat": r.as_quat(),
                    "detected_scale": scale,
                }
                self.buffer.add_overall_stats(lm_episode_stats)
                logger.debug(f"(location, rotation, scale): {pose_and_scale}")

        return pose_and_scale

    def get_object_rotation(
        self, sensed_displacements, model_displacements, get_reverse_r=False
    ):
        """Calculate the rotation between two sets of displacement vectors.

        Args:
            sensed_displacements: The displacements that were sensed.
            model_displacements: The displacements in the model that were matched to the
                sensed displacements.
            get_reverse_r: Whether to get the rotation that turns the model such that it
                would produce the sensed_displacements (False) or the rotation needed to
                turn the sensed_displacements into the model displacements.

        Returns:
            The rotation in Euler angles, as a matrix, and as a Rotation object.
        """
        try:
            if get_reverse_r:
                r, _ = Rotation.align_vectors(sensed_displacements, model_displacements)
            else:
                r, _ = Rotation.align_vectors(model_displacements, sensed_displacements)
        except UserWarning:
            # This can happen if the displacements that were sampled lie in one plane
            # such that we can not determine the rotation along all three axes.
            print("could not determine rotation uniquely -> keep moving!")
            return None, None

        r_euler = np.round(r.as_euler("xyz", degrees=True), 3)
        r_matrix = r.as_matrix()
        return r_euler, r_matrix, r

    def get_object_scale(self, sensed_displacement, model_displacement):
        """Calculate the objects scale given sensed and model displacements.

        Returns:
            The scale of the object.
        """
        return np.linalg.norm(sensed_displacement) / np.linalg.norm(model_displacement)

    @property
    def _hypotheses(self) -> DisplacementHypotheses:
        return DisplacementHypotheses(
            possible_matches=self.possible_matches,
            possible_paths=self.possible_paths,
            next_possible_paths=self.next_possible_paths,
            scale_factors=self.scale_factors,
            first_displacement_len=self.first_displacement_len,
            previous_normal=self.previous_normal,
        )

    @_hypotheses.setter
    def _hypotheses(self, hypotheses: DisplacementHypotheses) -> None:
        self.possible_matches = hypotheses.possible_matches
        self.possible_paths = hypotheses.possible_paths
        self.next_possible_paths = hypotheses.next_possible_paths
        self.scale_factors = hypotheses.scale_factors
        self.first_displacement_len = hypotheses.first_displacement_len
        self.previous_normal = hypotheses.previous_normal

    def _add_detailed_stats(self, stats):
        stats["possible_paths"] = self.get_possible_paths()
        return stats


class DisplacementGraphMemory(GraphMemory):
    """Graph memory that stores graphs with displacements as edges."""

    def __init__(self, match_attribute, *args, **kwargs):
        """Initialize Graph memory."""
        super().__init__(*args, **kwargs)
        self.match_attribute = match_attribute

    # =============== Public Interface Functions ===============

    # ------------------- Main Algorithm -----------------------
    def get_initial_hypotheses(self):
        possible_matches = self.get_all_models_in_memory()
        possible_paths = {}
        next_possible_paths = {}  # Need this for scale factors to work
        scale_factors = {}

        for graph_id in self.get_memory_ids():
            first_input_channel = self.get_input_channels_in_graph(graph_id)[0]
            next_possible_paths[graph_id] = np.swapaxes(
                self.get_graph(graph_id, first_input_channel).edge_index, 0, 1
            )
            if self.get_graph(graph_id, first_input_channel).x.ndim > 1:
                # Features of nodes contain more than just IDs (i.e. RGBA)
                possible_paths[graph_id] = self.get_graph_node_ids(
                    graph_id, first_input_channel
                )
            else:
                possible_paths[graph_id] = np.array(
                    self.get_graph(graph_id, first_input_channel).x
                )
            scale_factors[graph_id] = np.array(
                self.get_graph(graph_id, first_input_channel).edge_attr[:, 0]
            )
        return (
            possible_matches,
            possible_paths,
            next_possible_paths,
            scale_factors,
        )

    # ------------------ Logging & Saving ----------------------
    def load_state_dict(self, memento: Memento) -> None:
        logger.info("loading models")
        for obj_name, model in memento.items():
            logger.debug(f"loading {obj_name}: {model}")
            for input_channel in model:
                if (self.match_attribute == "PPF") and (
                    model[input_channel].has_ppf is False
                ):
                    model[input_channel].add_ppf_to_graph()
            self._add_graph_to_memory(model, obj_name)

    # ======================= Private ==========================

    # ------------------- Main Algorithm -----------------------
    def _build_graph(self, locations, features, graph_id, input_channel):
        """Build a k nearest neighbor graph from a list of observations.

        Custom version of super._build_graph that adds edges to the graph
        and attaches point pair features to them if this is the match_attribute.

        Args:
            locations: List of x,y,z locations.
            features: Features observed at the locations.
            graph_id: Name of the object.
            input_channel: ?
        """
        logger.info("Adding a new graph to memory.")

        model = GraphObjectModel(
            object_id=graph_id,
        )
        graph_delta_thresholds = (
            None
            if self.graph_delta_thresholds is None
            else self.graph_delta_thresholds[input_channel]
        )
        model.build_model(
            locations,
            features,
            k_n=self.k,
            graph_delta_thresholds=graph_delta_thresholds,
        )
        if self.match_attribute == "PPF":
            model.add_ppf_to_graph()
        if graph_id not in self.models_in_memory:
            self.models_in_memory[graph_id] = {}
        self.models_in_memory[graph_id][input_channel] = model
        logger.info(f"Added new graph with id {graph_id} to memory.")
