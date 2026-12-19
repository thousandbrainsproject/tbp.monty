# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Base classes for the data sent in learning module (LM) telemetry events."""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Final, Self

from pydantic import BaseModel

from tbp.monty.frameworks.models.abstract_monty_classes import LearningModule
from tbp.monty.telemetry.schemas import TelemetryEvent

if TYPE_CHECKING:
    from tbp.monty.frameworks.models.graph_matching import GraphLM


class LMStateUpdate(BaseModel, metaclass=abc.ABCMeta):
    """Base class for a piece of learning module state to report through telemetry.

    Pydantic does not deep-copy field values. If the LM later modifies a list or dict in
    place, the change may show up in states that were already emitted. Copy such values
    in `from_graph_lm()` if they must not change.
    """

    VERSION: Final[int] = 1
    """Model version number, incremented on backwards-incompatible field changes.
    For use by a model validator or discriminated union."""

    @classmethod
    @abc.abstractmethod
    def from_graph_lm(cls, lm: GraphLM) -> Self:
        """Creates the state update from a learning module.

        Args:
            lm: Learning module to read from.

        Returns:
            The state update.
        """
        ...

    @classmethod
    def make_event(cls, lm: GraphLM) -> TelemetryEvent:
        """Creates the state update from an LM and returns an event carrying it.

        The event kind is the name of the class.

        Args:
            lm: Learning module to read from.

        Returns:
            The payload-carrying event.
        """
        return LMTelemetryPayload.make_event(
            kind=cls.__name__,
            lm=lm,
            state_bundle={cls: cls.from_graph_lm(lm)},
        )


type LMStateBundle = dict[type[LMStateUpdate], LMStateUpdate]
"""State updates keyed by their own type, e.g. ``{MyState: MyState(...)}``."""


class LMTelemetryPayload(BaseModel):
    """A bundle of state updates, along with the ID and type of the LM it came from.

    LMs emit it in the ``event_payload`` field of a `TelemetryEvent`. To report a single
    state, use `LMStateUpdate.make_event()`. To report several at once, you may do::

        telemeter.info(
            LMTelemetryPayload.make_event(
                kind="MyLMTelemetry",
                lm=lm,
                state_bundle={
                    MyStateA: MyStateA.from_graph_lm(lm),
                    MyStateB: MyStateB.from_graph_lm(lm),
                },
            )
        )
    """

    lm_id: str
    """Learning module ID."""

    lm_type: type[LearningModule]
    """Learning module class. Serialized as the class name."""

    state_bundle: LMStateBundle
    """State updates keyed by their own type."""

    @classmethod
    def make_event(
        cls, kind: str, lm: GraphLM, state_bundle: LMStateBundle
    ) -> TelemetryEvent:
        """Creates an event that reports the given states, ready to be emitted.

        Args:
            kind: Name that identifies this type of event.
            lm: Learning module that the states came from.
            state_bundle: State updates to report.

        Returns:
            The event, carrying an `LMTelemetryPayload`.
        """
        return TelemetryEvent.from_payload(
            kind=kind,
            payload=cls(
                lm_id=lm.learning_module_id,
                lm_type=type(lm),
                state_bundle=state_bundle,
            ),
        )
