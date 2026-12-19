# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

from __future__ import annotations

import json
import logging
import threading
from typing import Any, Self, cast
from unittest import TestCase

from hypothesis import given
from hypothesis import strategies as st

from tbp.monty import telemetry
from tbp.monty.frameworks.models import graph_matching
from tbp.monty.frameworks.models.abstract_monty_classes import LearningModule
from tbp.monty.frameworks.models.graph_matching import GraphLM
from tbp.monty.telemetry.formatters import JsonFormatter
from tbp.monty.telemetry.learning_modules.models.base import (
    LMStateBundle,
    LMStateUpdate,
    LMTelemetryPayload,
)
from tbp.monty.telemetry.learning_modules.tracker import LMTelemetryTracker
from tbp.monty.telemetry.schemas import TelemetryEvent
from tests.unit.frameworks.models.fakes.learning_modules import FakeLearningModule


class FakeStateA(LMStateUpdate):
    value: int = 0

    @classmethod
    def from_graph_lm(cls, lm: GraphLM) -> Self:  # noqa: ARG003
        return cls()


class FakeStateB(LMStateUpdate):
    value: int = 0

    @classmethod
    def from_graph_lm(cls, lm: GraphLM) -> Self:  # noqa: ARG003
        return cls()


FAKE_STATE_TYPES: list[type[FakeStateA | FakeStateB]] = [FakeStateA, FakeStateB]
FAKE_LM_IDS = ["lm_0", "lm_1", "lm_2"]


def make_payload(*states: LMStateUpdate, lm_id: str = "lm_0") -> LMTelemetryPayload:
    bundle: LMStateBundle = {type(state): state for state in states}
    return LMTelemetryPayload(lm_id=lm_id, lm_type=LearningModule, state_bundle=bundle)


def make_lm(lm_id: str = "lm_0") -> GraphLM:
    lm = cast("Any", FakeLearningModule())  # type: ignore[abstract]
    lm.learning_module_id = lm_id
    return lm


def lm_id_strategy() -> st.SearchStrategy[str]:
    return st.text(min_size=1, max_size=20)


@st.composite
def state_bundle_strategy(draw: st.DrawFn) -> LMStateBundle:
    state_types = draw(st.sets(st.sampled_from(FAKE_STATE_TYPES), min_size=1))
    return {cls: cls(value=draw(st.integers())) for cls in state_types}


@st.composite
def payloads_strategy(draw: st.DrawFn) -> list[LMTelemetryPayload]:
    """Draws payloads from a few LMs, so that several often come from the same LM.

    Returns:
        The payloads.
    """
    payload = st.builds(
        LMTelemetryPayload,
        lm_id=st.sampled_from(FAKE_LM_IDS),
        lm_type=st.just(LearningModule),
        state_bundle=state_bundle_strategy(),
    )
    return draw(st.lists(payload, max_size=10))


class LMTelemetryTrackerTest(TestCase):
    def setUp(self) -> None:
        self.telemeter = telemetry.getTelemeter(graph_matching.__name__)
        self.addCleanup(self.telemeter.setLevel, self.telemeter.level)
        self.telemeter.setLevel(logging.INFO)

        self.tracker = LMTelemetryTracker()
        self.addCleanup(self.tracker.unsubscribe)

    def test_records_emitted_state(self) -> None:
        self.telemeter.info(FakeStateA.make_event(make_lm()))

        self.assertEqual(self.tracker.get_state("lm_0", FakeStateA), FakeStateA())

    @given(lm_id=lm_id_strategy(), bundle=state_bundle_strategy())
    def test_records_all_states_of_an_emitted_bundle(
        self, lm_id: str, bundle: LMStateBundle
    ) -> None:
        self.tracker.clear()

        event = LMTelemetryPayload.make_event("Event", make_lm(lm_id), bundle)
        self.telemeter.info(event)

        self.assertEqual(self.tracker.lm_ids(), [lm_id])
        self.assertEqual(self.tracker.get_bundle(lm_id), bundle)

    def test_ignores_events_without_payload(self) -> None:
        self.telemeter.info(TelemetryEvent(kind="Other"))

        self.assertEqual(self.tracker.lm_ids(), [])

    @given(
        event_payload=st.one_of(
            st.none(),
            st.integers(),
            st.text(),
            st.dictionaries(st.text(), st.integers()),
            st.builds(FakeStateA, value=st.integers()),
        )
    )
    def test_ignores_events_with_other_payloads(self, event_payload: Any) -> None:
        self.tracker.clear()

        self.telemeter.info(TelemetryEvent(kind="Other", event_payload=event_payload))

        self.assertEqual(self.tracker.lm_ids(), [])

    def test_receives_nothing_after_unsubscribe(self) -> None:
        self.tracker.unsubscribe()
        self.telemeter.info(FakeStateA.make_event(make_lm()))

        self.assertEqual(self.tracker.lm_ids(), [])

    def test_unknown_lm_returns_none(self) -> None:
        self.assertIsNone(self.tracker.get_state("lm_0", FakeStateA))
        self.assertEqual(self.tracker.lm_ids(), [])

    def test_unknown_state_type_for_known_lm_returns_none(self) -> None:
        self.tracker.update(make_payload(FakeStateA()))

        self.assertIsNone(self.tracker.get_state("lm_0", FakeStateB))

    @given(payloads=payloads_strategy())
    def test_keeps_latest_state_of_each_type_per_lm(
        self, payloads: list[LMTelemetryPayload]
    ) -> None:
        self.tracker.clear()

        for payload in payloads:
            self.tracker.update(payload)

        for lm_id in FAKE_LM_IDS:
            for state_type in FAKE_STATE_TYPES:
                received = [
                    payload.state_bundle[state_type]
                    for payload in payloads
                    if payload.lm_id == lm_id and state_type in payload.state_bundle
                ]
                expected = received[-1] if received else None
                self.assertIs(self.tracker.get_state(lm_id, state_type), expected)

    def test_partial_bundle_keeps_other_states(self) -> None:
        old_a = FakeStateA(value=1)
        state_b = FakeStateB()
        new_a = FakeStateA(value=2)

        self.tracker.update(make_payload(old_a, state_b))
        self.tracker.update(make_payload(new_a))

        self.assertIs(self.tracker.get_state("lm_0", FakeStateA), new_a)
        self.assertIs(self.tracker.get_state("lm_0", FakeStateB), state_b)

    def test_bundle_is_not_changed_by_later_payloads_or_clear(self) -> None:
        old_a = FakeStateA(value=1)
        self.tracker.update(make_payload(old_a))
        bundle = self.tracker.get_bundle("lm_0")

        self.tracker.update(make_payload(FakeStateA(value=2), FakeStateB()))
        self.tracker.clear()

        self.assertEqual(bundle, {FakeStateA: old_a})

    def test_thread_safety_of_methods_accessing_states(self) -> None:
        # Real race conditions are too rare to test reliably. Instead, this thread holds
        # the lock as if it were in the middle of accessing the states, and each method
        # is called from another thread, where it must wait until the lock is released.
        methods = {
            "update": lambda: self.tracker.update(make_payload(FakeStateA())),
            "get_state": lambda: self.tracker.get_state("lm_0", FakeStateA),
            "get_bundle": lambda: self.tracker.get_bundle("lm_0"),
            "lm_ids": self.tracker.lm_ids,
            "clear": self.tracker.clear,
        }
        for name, method in methods.items():
            with self.subTest(method=name):
                other_thread = threading.Thread(target=method, daemon=True)
                with self.tracker._states_lock:
                    other_thread.start()
                    other_thread.join(timeout=0.05)
                    self.assertTrue(other_thread.is_alive(), "did not wait for lock")
                other_thread.join(timeout=5)
                self.assertFalse(other_thread.is_alive(), "did not finish")

    def test_lookup_matches_exact_class_only(self) -> None:
        self.tracker.update(make_payload(FakeStateA()))

        self.assertIsNone(
            self.tracker.get_state("lm_0", LMStateUpdate)  # type: ignore[type-abstract]
        )
