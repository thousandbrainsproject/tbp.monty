# Copyright 2025-2026 Thousand Brains Project
# Copyright 2022-2024 Numenta Inc.
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any

from tbp.monty.cmp import AttentionRegion, Goal, Location, Message
from tbp.monty.context import RuntimeContext
from tbp.monty.experiment.primary_target import PrimaryTarget
from tbp.monty.frameworks.experiments.mode import ExperimentMode
from tbp.monty.frameworks.models.abstract_monty_classes import LearningModule
from tbp.monty.memento import Memento

__all__ = ["FakeLearningModule"]


class FakeLearningModule(LearningModule):
    """Dummy placeholder class used only for tests."""

    def __init__(self) -> None:
        self.test_attr_1 = True
        self.test_attr_2 = True

    def init_from_ltm(self) -> None:
        pass

    def matching_step(self, ctx: RuntimeContext, percepts: Sequence[Message]) -> None:
        pass

    def exploratory_step(
        self, ctx: RuntimeContext, percepts: Sequence[Message]
    ) -> None:
        pass

    def receive_votes(self, votes: Collection[Any]) -> None:
        pass

    def send_out_vote(self) -> Any:
        pass

    def state_dict(self) -> Memento:
        return dict(test_attr_1=self.test_attr_1, test_attr_2=self.test_attr_2)

    def load_state_dict(self, memento: Memento) -> None:
        self.test_attr_1 = memento["test_attr_1"]
        self.test_attr_2 = memento["test_attr_2"]

    def reset_stm(self) -> None:
        pass

    def fixme_reset_ground_truth(
        self, primary_target: PrimaryTarget | None = None
    ) -> None:
        pass

    def update_ltm_from_stm(self) -> None:
        pass

    def fixme_update_ground_truth(self) -> None:
        pass

    def set_experiment_mode(self, mode: ExperimentMode) -> None:
        pass

    def propose_goals(self) -> list[Goal]:
        return []

    def propose_region(self) -> AttentionRegion:
        return AttentionRegion.empty()

    def get_output(self) -> Message | None:
        pass

    def path_integrate(self, messages: Collection[Location]) -> None:
        pass

    def receive(
        self,
        ctx: RuntimeContext,
        sm_percepts: Collection[Message] | None,
        lm_percepts: Collection[Message],
        lm_contexts: Collection[Message],
        lm_votes: Collection[Message],
    ) -> None:
        pass

    def message(
        self,
        ctx: RuntimeContext,  # noqa: ARG002
    ) -> tuple[
        list[tuple[str, Message]],
        Message | None,
        list[Message],
        list[Goal],
        AttentionRegion,
    ]:
        return [], None, [], [], AttentionRegion.empty()
