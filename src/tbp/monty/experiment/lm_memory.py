# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt

from tbp.monty.experiment.primary_target import PrimaryTarget
from tbp.monty.geometry import Rotation
from tbp.monty.math import EulerAnglesXYZ, VectorXYZ

__all__ = [
    "DetectedObject",
    "LMMemory",
    "SupervisedDetections",
    "parse_lm_memory",
]


class LMMemory(StrEnum):
    """What the experiment does with an LM's long-term memory after an episode."""

    FROZEN = "frozen"
    """The memory is not updated."""
    UNSUPERVISED = "unsupervised"
    """The memory is updated with the object and pose the LM detected."""
    SUPERVISED = "supervised"
    """The memory is updated with the object and pose of the primary target."""


def parse_lm_memory(
    lm_memory: Mapping[str, str], learning_module_ids: Collection[str]
) -> dict[str, LMMemory]:
    """Parse the `lm_memory` experiment setting.

    Args:
        lm_memory: The memory setting of each LM, by learning module ID.
        learning_module_ids: The IDs of the LMs of the Monty model.

    Returns:
        The memory setting of each LM, by learning module ID.

    Raises:
        ValueError: If the keys of `lm_memory` are not exactly `learning_module_ids`,
            or a value is not the name of an `LMMemory` member.
    """
    missing_ids = sorted(set(learning_module_ids) - set(lm_memory))
    unknown_ids = sorted(set(lm_memory) - set(learning_module_ids))
    if missing_ids or unknown_ids:
        raise ValueError(
            "lm_memory must have one entry per learning module. "
            f"Missing: {missing_ids}. Unknown: {unknown_ids}."
        )
    return {lm_id: LMMemory(setting) for lm_id, setting in lm_memory.items()}


@dataclass(frozen=True)
class DetectedObject:
    """An object and its pose, as a learning module reports them when it detects one."""

    object_name: str
    location_on_model: npt.NDArray[np.float64]
    """Location of the object in the reference frame of its model."""
    location_rel_body: npt.NDArray[np.float64]
    """Location of the object relative to the body."""
    rotation: Rotation
    """Rotation of the object."""
    euler_rotation: npt.NDArray[np.float64] | EulerAnglesXYZ
    """`rotation` as Euler angles, as the primary target gives them."""
    scale: VectorXYZ


class SupervisedDetections:
    """Builds the detections that supervised LMs store, from the primary target.

    An object's model is anchored to where the object was the first time it was shown.
    Later episodes that show the object somewhere else are stored relative to that
    location.
    """

    def __init__(self, sensor_positions: npt.NDArray[np.float64]) -> None:
        """Initialize with no objects seen.

        Args:
            sensor_positions: Position of each sensor relative to the agent. LM `i`
                is assumed to read sensor `i`.
        """
        self._sensor_positions = sensor_positions
        self._first_object_locations: dict[str, VectorXYZ] = {}

    def record_first_location(self, target: PrimaryTarget) -> None:
        """Record where `target` is, if its object has not been shown before."""
        if target.object_name not in self._first_object_locations:
            self._first_object_locations[target.object_name] = target.position

    def detected_object(self, lm_index: int, target: PrimaryTarget) -> DetectedObject:
        """Return `target` as the detection of the LM at `lm_index`.

        Args:
            lm_index: Index of the LM in the Monty model.
            target: The primary target of the episode.

        Returns:
            The object and pose of `target`, shifted by the offset of the LM's sensor
            from the first sensor.
        """
        rotation = Rotation.from_quat(target.quat_rotation)
        location_on_model = np.array(self._first_object_locations[target.object_name])
        location_rel_body = np.array(target.position)
        if lm_index > 0:
            lm_offset = self._sensor_positions[lm_index] - self._sensor_positions[0]
            location_rel_body += lm_offset
            # Rotate offset into model RF
            location_on_model += rotation.inv().apply(lm_offset)
        return DetectedObject(
            object_name=target.object_name,
            location_on_model=location_on_model,
            location_rel_body=location_rel_body,
            rotation=rotation,
            euler_rotation=target.euler_rotation,
            scale=target.scale,
        )
