# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

from collections.abc import Callable, Collection, Sequence

from tbp.monty.cmp import Message
from tbp.monty.context import RuntimeContext
from tbp.monty.frameworks.models.displacement_matching import DisplacementGraphLM
from tbp.monty.frameworks.models.evidence_matching.learning_module import (
    EvidenceGraphLM,
)
from tbp.monty.frameworks.models.graph_matching import GraphLM
from tbp.monty.runtime import is_location_only_step

__all__ = [
    "NoMatchingDisplacementGraphLM",
    "NoMatchingEvidenceGraphLM",
    "buffer_percepts",
]


def buffer_percepts(
    lm: GraphLM,
    sm_percepts: Collection[Message] | None,
    lm_percepts: Collection[Message],
    add_displacements: Callable[[list[Message]], Sequence[Message]],
) -> None:
    """Append the percepts to the buffer of `lm` without matching them.

    This is the part of `GraphLM.receive` that runs before the hypotheses are updated.
    The buffer ends up with the same locations, features, and displacements as it has
    after a matching step.

    Args:
        lm: The learning module that receives the percepts.
        sm_percepts: The percepts from sensor modules, or None on a recurrent step.
        lm_percepts: The percepts from other learning modules.
        add_displacements: Sets the displacement since the last buffered percept on
            each percept. Learning modules compute displacements differently, so
            the caller passes its own.
    """
    if sm_percepts is not None and is_location_only_step(sm_percepts):
        lm.add_lm_processing_to_buffer_stats(lm_processed=False)
        lm.stepwise_targets_list.append(lm.stepwise_target_object)
        return

    percepts = (
        [*sm_percepts, *lm_percepts] if sm_percepts is not None else [*lm_percepts]
    )
    buffer_data = add_displacements(percepts)
    lm.buffer.append(buffer_data)
    lm.buffer.append_input_percepts(percepts)
    lm.add_lm_processing_to_buffer_stats(lm_processed=True)


class NoMatchingDisplacementGraphLM(DisplacementGraphLM):
    """A `DisplacementGraphLM` that buffers its percepts and never matches them.

    Its possible matches stay as they were at the start of the episode. Use it for a
    learning module that is told what it is sensing and only has to build a model.
    """

    def receive(
        self,
        ctx: RuntimeContext,  # noqa: ARG002
        sm_percepts: Collection[Message] | None,
        lm_percepts: Collection[Message],
        lm_contexts: Collection[Message],  # noqa: ARG002
        lm_votes: Collection[Message],  # noqa: ARG002
    ) -> None:
        buffer_percepts(self, sm_percepts, lm_percepts, self._add_displacements)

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

    def receive(
        self,
        ctx: RuntimeContext,  # noqa: ARG002
        sm_percepts: Collection[Message] | None,
        lm_percepts: Collection[Message],
        lm_contexts: Collection[Message],  # noqa: ARG002
        lm_votes: Collection[Message],  # noqa: ARG002
    ) -> None:
        buffer_percepts(self, sm_percepts, lm_percepts, self._add_displacements)

    def update_terminal_condition(self) -> None:
        """Leave the terminal state as it is.

        This learning module has no hypotheses to check, so it never reaches "match"
        or "no_match" on its own.
        """
