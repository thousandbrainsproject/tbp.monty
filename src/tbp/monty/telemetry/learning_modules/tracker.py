# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Tracker for learning module (LM) telemetry."""

import threading
from typing import cast

from tbp.monty.frameworks.models import graph_matching
from tbp.monty.telemetry.handlers import TelemetryHandler
from tbp.monty.telemetry.learning_modules.models.base import (
    LMStateBundle,
    LMStateUpdate,
    LMTelemetryPayload,
)
from tbp.monty.telemetry.schemas import TelemetrySchema


class LMTelemetryTracker(TelemetryHandler):
    """Listens for LM telemetry events and stores the latest state updates of each LM.

    Only the most recent state of each type is kept. Together, they form a partial copy
    of each LM, limited to what the LM reported.

    The tracker does not know when an episode ends. The experiment must explicitly call
    the `clear()` method.

    Methods can be called from any thread, including while events are being received.
    """

    _states: dict[str, LMStateBundle]
    """Structure: {lm_id: {state_type: state, ...}, ...}
    Only access while holding `_states_lock`."""

    _states_lock: threading.Lock
    """Thread safety lock for `_states`."""

    def __init__(self, **kwargs) -> None:
        """Creates the tracker and attaches to loggers.

        Args:
            **kwargs: Forwarded to superclass.
        """
        self._states = {}
        self._states_lock = threading.Lock()
        super().__init__(**kwargs)

    @property
    def logger_names(self) -> list[str]:
        """Names of the telemetry loggers to listen to."""
        return [f"telemetry.{graph_matching.__name__}"]

    def _consume(self, schema: TelemetrySchema) -> None:
        """Processes the payload of an incoming event, if present."""
        payload = (schema.model_extra or {}).get("event_payload")
        if isinstance(payload, LMTelemetryPayload):
            self.update(payload)

    def update(self, payload: LMTelemetryPayload) -> None:
        """Merges an incoming payload's state bundle into the tracker.

        Args:
            payload: The incoming payload.
        """
        with self._states_lock:
            self._states.setdefault(payload.lm_id, {}).update(payload.state_bundle)

    def get_state[T: LMStateUpdate](self, lm_id: str, state_type: type[T]) -> T | None:
        """Returns the last state of a specific type received for an LM.

        Args:
            lm_id: Learning module ID.
            state_type: The exact `LMStateUpdate` subtype to look up.

        Returns:
            The state, or ``None`` if none found.
        """
        with self._states_lock:
            return cast("T | None", self._states.get(lm_id, {}).get(state_type))

    def get_bundle(self, lm_id: str) -> LMStateBundle:
        """Obtains the current bundle of latest states received for a particular LM.

        All its states are from the same moment. Later payloads do not change it.

        Args:
            lm_id: Learning module ID.

        Returns:
            A copy of the state bundle; empty if nothing was recorded for the LM.
        """
        with self._states_lock:
            return self._states.get(lm_id, {}).copy()

    def lm_ids(self) -> list[str]:
        """Returns the IDs of all tracked LMs, in order of first received payload.

        Returns:
            The learning module IDs.
        """
        with self._states_lock:
            return list(self._states.keys())

    def clear(self) -> None:
        """Removes all tracked LMs and states."""
        with self._states_lock:
            self._states.clear()
