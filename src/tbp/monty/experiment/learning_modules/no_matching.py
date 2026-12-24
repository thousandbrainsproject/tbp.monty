# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

from collections.abc import Collection

from tbp.monty.cmp import Message
from tbp.monty.context import RuntimeContext
from tbp.monty.frameworks.models.displacement_matching import DisplacementGraphLM
from tbp.monty.frameworks.models.evidence_matching.learning_module import (
    EvidenceGraphLM,
)

__all__ = [
    "NoMatchingDisplacementGraphLM",
    "NoMatchingEvidenceGraphLM",
]


class NoMatchingDisplacementGraphLM(DisplacementGraphLM):
    """A `DisplacementGraphLM` that buffers its percepts and never matches them.

    Its possible matches stay as they were at the start of the episode. Use it for a
    learning module that is told what it is sensing and only has to build a model.
    """

    def _match(
        self,
        ctx: RuntimeContext,
        percepts: Collection[Message],
        *,
        first_movement_detected: bool,
    ) -> None:
        """Skip matching. The percepts are already in the buffer."""

    def update_terminal_condition(self) -> None:
        """Leave the terminal state as it is.

        This learning module has no hypotheses to check, so it never reaches "match"
        or "no_match" on its own.
        """


class NoMatchingEvidenceGraphLM(EvidenceGraphLM):
    """An `EvidenceGraphLM` that buffers its percepts and never updates hypotheses.

    Its evidence and most likely hypothesis stay as they were at the start of the
    episode. Use it for a learning module that is told what it is sensing and only has
    to build a model.
    """

    def _match(
        self,
        ctx: RuntimeContext,
        percepts: Collection[Message],
        *,
        first_movement_detected: bool,
    ) -> None:
        """Skip matching. The percepts are already in the buffer."""

    def update_terminal_condition(self) -> None:
        """Leave the terminal state as it is.

        This learning module has no hypotheses to check, so it never reaches "match"
        or "no_match" on its own.
        """
