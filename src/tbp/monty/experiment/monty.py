# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

from typing import Protocol

from tbp.monty.experiment.primary_target import PrimaryTarget
from tbp.monty.frameworks.environments.environment import SemanticID

__all__ = [
    "ExperimentMonty",
]


class ExperimentMonty(Protocol):
    """Experiment interface to Monty model."""

    primary_target: PrimaryTarget | None
    """Primary target to recognize."""
    semantic_id_to_label: dict[SemanticID, str] | None
    """Mapping from semantic IDs to class labels."""

    def reset(self) -> None:
        """Reset the internal state of this Monty model."""
        ...

    def fixme_set_ground_truth(
        self,
        primary_target: PrimaryTarget | None = None,
        semantic_id_to_label: dict[SemanticID, str] | None = None,
    ) -> None:
        """Provide ground truth from experiment supervision.

        Args:
            primary_target: Optional primary target to recognize.
            semantic_id_to_label: Optional mapping from IDs to labels.
        """
        ...
