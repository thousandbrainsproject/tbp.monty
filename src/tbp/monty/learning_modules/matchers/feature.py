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
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt
from sklearn.neighbors import KDTree

from tbp.monty.cmp import Message
from tbp.monty.context import RuntimeContext
from tbp.monty.frameworks.models.object_model import GraphObjectModel
from tbp.monty.frameworks.utils.graph_matching_utils import (
    get_initial_possible_poses,
    possible_sensed_directions,
)
from tbp.monty.frameworks.utils.spatial_arithmetics import (
    align_orthonormal_vectors,
    get_angle,
    rotate_pose_vectors,
)
from tbp.monty.geometry import Rotation, SurfacePoseVectors
from tbp.monty.learning_modules.matcher import (
    Matcher,
    MatchResult,
    select_query_features,
)

if TYPE_CHECKING:
    from tbp.monty.frameworks.models.feature_location_matching import (
        FeatureGraphMemory,  # ruff:ignore[runtime-import-in-type-checking-block]
    )

__all__ = ["FeatureHypotheses", "FeatureMatcher"]


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FeatureHypotheses:
    """Locations and poses on the stored graphs that are consistent with the percepts.

    All dictionaries have graph IDs as keys.
    """

    possible_matches: dict[str, dict[str, GraphObjectModel]]
    """Models of the objects that are still possible, by input channel."""

    possible_paths: dict[str, Any]
    """Possible paths on each object. Each path is a sequence of locations."""

    possible_poses: dict[str, Any]
    """Possible poses of each object, for each of its possible paths."""


class FeatureMatcher(Matcher[FeatureHypotheses]):
    """Matches sensed features at locations to the features stored in graphs."""

    _graph_memory: FeatureGraphMemory
    _tolerances: dict[str, dict[str, Any]]
    _max_match_distance: float
    _initial_possible_poses: list[Rotation] | None
    _umbilical_num_poses: int

    def __init__(
        self,
        graph_memory: FeatureGraphMemory,
        tolerances: dict[str, dict[str, Any]],
        max_match_distance: float,
        initial_possible_poses: Literal["uniform", "informed"]
        | list[npt.NDArray[np.float64]],
        umbilical_num_poses: int,
    ) -> None:
        """Initialize the matcher.

        Args:
            graph_memory: The graph memory to use for matching.
            tolerances: How much can each observed feature deviate from the stored
                features to still be considered a match.
            max_match_distance: Maximum distance for a match to be considered valid.
            initial_possible_poses: Either "uniform" or "informed" sampling or a
                specific list of Euler angles specifying the poses themselves.
            umbilical_num_poses: Number of sampled rotations in the direction of
                the plane perpendicular to the surface normal. These are sampled at
                umbilical points (i.e., points where PC directions are undefined).
        """
        super().__init__()
        self._graph_memory = graph_memory
        self._tolerances = tolerances
        self._max_match_distance = max_match_distance
        self._initial_possible_poses = get_initial_possible_poses(
            initial_possible_poses
        )
        self._umbilical_num_poses = umbilical_num_poses

    def match(
        self,
        ctx: RuntimeContext,
        percepts: Collection[Message],
        hypotheses: FeatureHypotheses,
        displacement: npt.NDArray[np.float64] | None,
    ) -> MatchResult[FeatureHypotheses]:
        features = select_query_features(percepts, self._tolerances)
        logger.debug(f"query: {[features, displacement]}")

        updated = FeatureHypotheses(
            possible_matches=dict(hypotheses.possible_matches),
            possible_paths=dict(hypotheses.possible_paths),
            possible_poses=dict(hypotheses.possible_poses),
        )
        for graph_id in hypotheses.possible_matches:
            consistent = self._update_matches_using_features(
                ctx, features, displacement, graph_id, updated
            )
            if not consistent:
                updated.possible_matches.pop(graph_id)
                updated.possible_poses[graph_id] = []
                updated.possible_paths[graph_id] = []

        return MatchResult(updated, list(updated.possible_matches))

    def _update_matches_using_features(
        self,
        ctx: RuntimeContext,
        features: dict[str, dict[str, Any]],
        displacement: npt.NDArray[np.float64] | None,
        graph_id: str,
        hypotheses: FeatureHypotheses,
    ) -> bool:
        """Use displacement to compare observed features to possible graph features.

        At first observation (no displacement yet):
            Check which nodes in the graph are consistent with the observed features.
            -> these will be the possible start locations.
            Initialize possible poses for each location. Either by taking hard coded
            poses in 45 degree increments or by using the pose dependent features to
            determine possible poses for each location.
        For each following step:
            Get list of nodes that match with the observed features.
            For each possible location (path):
                For each possible pose at this location:
                    - Take the displacement and rotate it by the pose.
                    - Search location = location + rotated displacement
                    - Find nearest node to search location in the list of matching
                      feature nodes.
                    - check if pose dependent features at this node match with tested
                      pose. If not, look at next closest node (if distance <
                      max_node_distance)
                    - If we find a nearby matching node, add the search location as a
                      new possible location to the path (and the pose to possible
                      poses for this path). If not, remove this pose from possible
                      poses. If no poses are left for this path, remove the path.
        return len(possible_paths) > 0

        Args:
            ctx: The runtime context.
            features: Observed features at current time step.
            displacement: Displacement from previous location to current.
            graph_id: ID of model that should be tested.
            hypotheses: The hypotheses. The paths and poses of the graph are updated.

        Returns:
            Whether we still have possible locations on this object.
        """
        if displacement is None:
            # This is the first observation before we moved -> check where in the
            # graph the feature can be found
            (
                path_start_ids,
                new_possible_paths,
            ) = self._graph_memory.get_nodes_with_matching_features(
                graph_id=graph_id,
                features=features,
                list_of_lists=True,
            )

            if self._initial_possible_poses is None:
                # Get initial poses informed by pose features
                new_possible_poses = list(hypotheses.possible_poses[graph_id])
                n_removed = 0
                for path_id, node_id in enumerate(path_start_ids):
                    possible_poses_for_path = self._get_informed_possible_poses(
                        ctx, graph_id, node_id, features
                    )
                    if len(possible_poses_for_path) > 0:
                        new_possible_poses.append(possible_poses_for_path)
                    else:
                        new_possible_paths.pop(path_id - n_removed)
                        n_removed += 1
            else:
                # use uniformly distributed initial poses (in 45 degree intervals)
                new_possible_poses = [
                    self._initial_possible_poses.copy()
                    for _ in range(len(new_possible_paths))
                ]
        else:
            # We have already moved -> guide the node matching with displacement
            (
                new_possible_paths,
                new_possible_poses,
            ) = self._get_new_possible_paths_and_poses(
                graph_id, features, displacement, hypotheses
            )

            if len(new_possible_poses) < 10:
                euler_poses = [
                    [
                        np.round(pose.inv().as_euler("xyz", degrees=True), 5)
                        for pose in path_poses
                    ]
                    for path_poses in new_possible_poses
                ]
                logger.info(
                    f"possible poses after matching for {graph_id}: {euler_poses}"
                )
        hypotheses.possible_paths[graph_id] = new_possible_paths
        hypotheses.possible_poses[graph_id] = new_possible_poses
        logger.debug(
            f"possible paths after matching for {graph_id}: {len(new_possible_paths)}"
        )
        return len(new_possible_paths) > 0

    def _get_new_possible_paths_and_poses(
        self,
        graph_id: str,
        features: dict[str, dict[str, Any]],
        displacement: npt.NDArray[np.float64],
        hypotheses: FeatureHypotheses,
    ) -> tuple[list[Any], list[Any]]:
        """Use new displacement and features to update possible paths and poses.

        Returns:
            New possible paths and poses.
        """
        first_input_channel = next(iter(features.keys()))
        new_possible_paths = []
        new_possible_poses = []

        (
            feature_matched_node_ids,
            feature_matched_locs,
        ) = self._graph_memory.get_nodes_with_matching_features(
            graph_id=graph_id,
            features=features,
        )

        # if no points have the right features, it can't be this object
        if len(feature_matched_node_ids) == 0:
            return [], []

        # create a new KDtree with only eligible nodes
        reduced_tree = KDTree(feature_matched_locs, leaf_size=2)

        for path_id, path in enumerate(hypotheses.possible_paths[graph_id]):
            node_pos = path[-1]

            for pose in hypotheses.possible_poses[graph_id][path_id]:
                # This will just be one after the first step.
                search_pos = node_pos + pose.apply(displacement.copy())

                searching_near_nodes = True
                num_loops = 0
                closest_node_ds, closest_reduced_node_ids = reduced_tree.query(
                    [search_pos],
                    k=len(feature_matched_node_ids),
                    sort_results=True,
                )
                while searching_near_nodes and num_loops < len(
                    feature_matched_node_ids
                ):
                    # Find closest node using KD Tree search
                    closest_node_id = feature_matched_node_ids[
                        closest_reduced_node_ids[0][num_loops]
                    ]
                    closest_node_d = closest_node_ds[0][num_loops]

                    if closest_node_d > self._max_match_distance:
                        searching_near_nodes = False
                    else:
                        # Check if the feature pose matches the tested pose
                        new_pos_features = self._graph_memory.get_features_at_node(
                            graph_id,
                            first_input_channel,
                            closest_node_id,
                            feature_keys=["pose_vectors", "pose_fully_defined"],
                        )
                        pose_vectors = rotate_pose_vectors(
                            features[first_input_channel]["pose_vectors"], pose
                        )
                        pose_fully_defined = features[first_input_channel][
                            "pose_fully_defined"
                        ]
                        node_pose_vectors = SurfacePoseVectors(
                            new_pos_features["pose_vectors"].reshape((3, 3))
                        )
                        pose_features_match = self._match_pose_dependent_features(
                            pose_vectors,
                            pose_fully_defined,
                            node_pose_vectors,
                            first_input_channel,
                        )
                        if pose_features_match:
                            searching_near_nodes = False
                            new_possible_paths.append(
                                np.append(path, [search_pos], axis=0)
                            )
                            new_possible_poses.append([pose])
                        else:
                            num_loops += 1
        return new_possible_paths, new_possible_poses

    def _match_pose_dependent_features(
        self,
        query_pose_vectors: SurfacePoseVectors,
        query_pose_fully_defined: bool,
        node_pose_vectors: SurfacePoseVectors,
        input_channel: str,
    ) -> bool:
        """Determine whether pose features match.

        Compares the angle between observed and stored pose_vectors (from SM this
        corresponds to surface normal and curvature direction) and checks whether it is
        below the specified tolerance.

        Args:
            query_pose_vectors: Observed pose vectors.
            query_pose_fully_defined: Whether observed pose vectors have fully defined
            pose.
            node_pose_vectors: Stored pose vectors in Object Model.
            input_channel: Name of input, e.g., patch_0.

        Returns:
            Whether feature matches given the tolerances
        """
        sn_angle = get_angle(
            query_pose_vectors.surface_normal,
            node_pose_vectors.surface_normal,
        )
        if query_pose_fully_defined:
            pc1_angle = get_angle(
                query_pose_vectors.principal_curvature_1,
                node_pose_vectors.principal_curvature_1,
            )
            # account for the fact the curvature directions can be flipped
            # by 180 degrees
            # TODO H: what to do at higher level LMs?
            pc1_angle = np.pi / 2 - np.abs(pc1_angle - np.pi / 2)
            consistent_pc1 = (
                pc1_angle < self._tolerances[input_channel]["pose_vectors"][1]
            )
            if not consistent_pc1:
                return False
        return bool(sn_angle < self._tolerances[input_channel]["pose_vectors"][0])

    def _get_informed_possible_poses(
        self,
        ctx: RuntimeContext,
        graph_id,
        node_id,
        sensed_features,
        n_samples=0,
        kappa=100,
    ):
        """Use the 1st input channel to get possible initial poses.

        Returns:
            Possible initial poses.
        """
        possible_poses = []
        all_input_channels = list(sensed_features.keys())
        first_input_channel = all_input_channels[0]
        node_directions = self._graph_memory.get_rotation_features_at_node(
            graph_id, node_id, first_input_channel
        )
        sensed_directions = sensed_features[first_input_channel]["pose_vectors"]
        # Check if PCs in patch are similar -> need to sample more directions
        if sensed_features[first_input_channel]["pose_fully_defined"]:
            # 2 possibilities since the curvature directions may be flipped
            possible_s_d = possible_sensed_directions(sensed_directions, 2)
        else:
            logger.debug(
                "PC 1 is similar to PC2 -> Their directions are not meaningful"
            )
            possible_s_d = possible_sensed_directions(
                sensed_directions, self._umbilical_num_poses
            )

        for s_d in possible_s_d:
            # Since we have orthonormal vectors and know their correspondence we can
            # directly calculate the rotation instead of using the Kabsch esimate used
            # in Rotation.align_vectors
            r, err = align_orthonormal_vectors(node_directions, s_d)
            if err < 1:
                possible_poses.append(r)
                for _ in range(n_samples):
                    # If we do this we need a better terminal condition for similar
                    # rotations or more robustness. n_sample currently set to 0.
                    rand_rot = ctx.rng.vonmises(0, kappa, 3)
                    rot = Rotation.from_euler(
                        "xyz", [rand_rot[0], rand_rot[1], rand_rot[2]]
                    )
                    r_sample = r * rot
                    possible_poses.append(r_sample)

        return possible_poses
