# Copyright 2025-2026 Thousand Brains Project
# Copyright 2021-2024 Numenta Inc.
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

import abc
from collections.abc import Collection, Sequence
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from tbp.monty.cmp import AttentionRegion, Goal, Location, Message
from tbp.monty.context import RuntimeContext
from tbp.monty.experiment.learning_module import ExperimentLearningModule
from tbp.monty.experiment.monty import ExperimentMonty
from tbp.monty.experiment.primary_target import PrimaryTarget
from tbp.monty.experiment.sensor_module import ResettableSensorModule
from tbp.monty.frameworks.actions.actions import Action
from tbp.monty.frameworks.agents import AgentID
from tbp.monty.frameworks.environments.environment import SemanticID
from tbp.monty.frameworks.experiments.mode import ExperimentMode
from tbp.monty.frameworks.models.motor_system_state import (
    AgentState,
    ProprioceptiveState,
)
from tbp.monty.frameworks.sensors import SensorID
from tbp.monty.geometry import OrientationMatrix, Rotation, SurfacePoseVectors
from tbp.monty.memento import Memento, Snapshotable
from tbp.monty.observations import SensorObservation

__all__ = [
    "AgentObservations",
    "GoalGenerator",
    "LMMemory",
    "LearningModule",
    "Monty",
    "ObjectModel",
    "Observations",
    "RuntimeContext",
    "RuntimeLearningModule",
    "SensorModule",
]


class AgentObservations(dict[SensorID, SensorObservation]):
    """Observations from an agent."""

    pass


class Observations(dict[AgentID, AgentObservations]):
    """Observations from the environment."""

    pass


class RuntimeMonty(Protocol):
    """Runtime interface to Monty."""

    _recurrent_steps: int

    def attention_filter_sm_percepts(self) -> None:
        """Filter sensor module percepts based on attention."""
        ...

    def attention_filter_goals(self) -> None:
        """Filter goals based on attention."""
        ...

    def step(
        self,
        ctx: RuntimeContext,
        observations: Observations,
        proprioceptive_state: ProprioceptiveState,
    ) -> Sequence[Action]:
        """Take a matching, exploratory, or custom user-defined step.

        Step taken depends on the value of self.step_type.

        Args:
            ctx: The runtime context.
            observations: The observations from the environment.
            proprioceptive_state: The proprioceptive state from the environment.

        Returns:
            The actions to take.
        """
        ...

    def motor_only_step(
        self,
        ctx: RuntimeContext,
        observations: Observations,
        proprioceptive_state: ProprioceptiveState,
    ) -> Sequence[Action]:
        """Take a step of the sensors and motor system only.

        This skips stepping the learning modules.

        Args:
            ctx: The runtime context.
            observations: The observations from the environment.
            proprioceptive_state: The proprioceptive state from the environment.

        Returns:
            The actions to take.
        """
        ...

    def path_integrate(self) -> None:
        """Perform path integration based on current observations and proprioception."""
        ...

    def learning_modules_receive(
        self, ctx: RuntimeContext, include_sm_percepts: bool = False
    ) -> None:
        """Learning modules receive and process messages.

        Args:
            ctx: The runtime context.
            include_sm_percepts: Whether to include sensor module percepts.
        """
        ...

    def learning_modules_message(self, ctx: RuntimeContext) -> None:
        """Learning modules send out messages.

        Args:
            ctx: The runtime context.
        """
        ...

    def learning_modules_vote(self) -> None:
        """Execute learning module voting. TODO: Fix voting and remove this method.

        Note that this is here to reproduce contemporary behavior during the transition
        to message flow.
        """
        ...

    def step_motor_system(
        self,
        ctx: RuntimeContext,
        observations: Observations,
        proprioceptive_state: ProprioceptiveState,
    ) -> Sequence[Action]:
        """Step the motor system based on current observations and proprioception.

        Args:
            ctx: The runtime context.
            observations: The observations from the environment.
            proprioceptive_state: The proprioceptive state from the environment.

        Returns:
            A sequence of actions to be executed by the motor system.
        """
        ...

    def step_sensor_modules(
        self,
        ctx: RuntimeContext,
        observations: Observations,
        proprioceptive_state: ProprioceptiveState,
    ) -> None:
        """Receive and process raw observations from the environment.

        Args:
            ctx: The runtime context.
            observations: The observations from the environment.
            proprioceptive_state: The proprioceptive state from the environment.
        """
        ...

    def snapshot(self) -> Memento:
        """Return an opaque snapshot of Monty state."""
        ...

    def restore(self, memo: Memento) -> None:
        """Restore Monty state from an opaque snapshot."""
        ...


class Monty(ExperimentMonty, RuntimeMonty, Snapshotable, metaclass=abc.ABCMeta):
    def full_step(
        self,
        ctx: RuntimeContext,
        observations: Observations,
        proprioceptive_state: ProprioceptiveState,
    ) -> Sequence[Action]:
        """Perform a Monty step.

        Args:
            ctx: The runtime context.
            observations: The observations from the environment.
            proprioceptive_state: The proprioceptive state from the environment.

        Returns:
            A sequence of actions to be executed by the motor system.
        """
        self.step_sensor_modules(ctx, observations, proprioceptive_state)
        self.attention_filter_sm_percepts()

        # This exists here to reproduce contemporary benchmark behavior. When this is
        # removed, the lower-level to higher-level messaging will be off-by-one step.
        # That is, higher-level learning module will receive messages one step late
        # compared to the sensor modules. The code prior to this refactor special-cased
        # this. However, the future intent is to have the recurrent inner loop handle
        # message propagation between levels correctly. Why don't we want this hack?
        # Because it only works for one level of the hierarchy, whereas a recurrent
        # inner loop would correctly propagate messages across all levels of the
        # hierarchy.
        #
        # TODO: Remove this bottom-up message hack and replace with recurrent inner loop
        #       instead.
        self._lm_percepts = {
            lm.learning_module_id: lm
            for lm in self.learning_modules
            if (p := lm.get_output()) is not None and p.pass_message
        }

        self.path_integrate()
        for step in range(self._recurrent_steps):
            is_first_step = step == 0
            self.learning_modules_receive(ctx, include_sm_percepts=is_first_step)
            self.learning_modules_message(ctx)
            self.learning_modules_vote()
        self.attention_filter_goals()
        return self.step_motor_system(ctx, observations, proprioceptive_state)

    @abc.abstractmethod
    def step(
        self,
        ctx: RuntimeContext,
        observations: Observations,
        proprioceptive_state: ProprioceptiveState,
    ) -> Sequence[Action]:
        pass

    @abc.abstractmethod
    def motor_only_step(
        self,
        ctx: RuntimeContext,
        observations: Observations,
        proprioceptive_state: ProprioceptiveState,
    ) -> Sequence[Action]:
        pass

    @abc.abstractmethod
    def state_dict(self) -> Memento:
        pass

    @abc.abstractmethod
    def load_state_dict(self, memento: Memento) -> None:
        pass

    ###
    # Methods that interact with the experiment
    ###

    @abc.abstractmethod
    def reset(self) -> None:
        pass

    @abc.abstractmethod
    def snapshot(self) -> Memento:
        pass

    @abc.abstractmethod
    def restore(self, memo: Memento) -> None:
        pass

    @abc.abstractmethod
    def fixme_set_ground_truth(
        self,
        primary_target: PrimaryTarget | None = None,
        semantic_id_to_label: dict[SemanticID, str] | None = None,
    ) -> None:
        pass

    @abc.abstractmethod
    def update_ltm(self) -> None:
        pass

    @abc.abstractmethod
    def set_experiment_mode(self, mode: ExperimentMode) -> None:
        pass


class RuntimeLearningModule(Protocol):
    """Monty runtime interface to a Learning Module."""

    def receive_votes(self, votes: Collection[Any]) -> None:
        """Process inbound voting data.

        TODO: Use `Message` type for votes rather than ad-hoc data?

        Args:
            votes: A collection of votes from other learning modules.
        """
        ...

    def send_out_vote(self) -> Any:
        """This method defines what data are sent to other learning modules.

        TODO: Use `Message` type for votes rather than ad-hoc data?

        Returns:
            This learning module's voting data.
        """
        ...

    def propose_goals(self) -> Sequence[Goal]:
        """Return the goals proposed by this LM's GSG if they exist.

        Returns:
            A collection of proposed Goals.
        """
        ...

    def propose_region(self) -> AttentionRegion:
        """Return the attention region to attend to."""
        ...

    def get_output(self) -> Message | None:
        """Return learning module output (same format as input)."""
        ...

    def init_from_ltm(self) -> None:
        """Initialize LM state from long-term memory.

        For example, getting initial hypotheses.
        """
        ...

    def path_integrate(self, messages: Collection[Location]) -> None:
        """Integrate path information from location messages.

        Args:
            messages: A collection of location messages to integrate.
        """
        ...

    def receive(
        self,
        ctx: RuntimeContext,
        sm_percepts: Collection[Message] | None,
        lm_percepts: Collection[Message],
        lm_contexts: Collection[Message],
        lm_votes: Collection[Message],
        compute_possible_matches: bool = True,
    ) -> None:
        """Receive and process messages.

        Args:
            ctx: The runtime context.
            sm_percepts: Percepts from sensor modules.
            lm_percepts: Percepts from learning modules.
            lm_contexts: Contexts from learning modules.
            lm_votes: Votes from learning modules.
            compute_possible_matches: Whether to compute possible matches.
        """
        ...

    def message(
        self,
        ctx: RuntimeContext,
    ) -> tuple[
        list[tuple[str, Message]],
        Message | None,
        list[Message],
        list[Goal],
        AttentionRegion,
    ]:
        """Send out messages.

        Args:
            ctx: The runtime context.

        Returns:
            (contexts, percept, votes, goals, region):
                contexts: list of (input_channel, context) tuples
                percept: percept message, if any
                votes: list of vote messages
                goals: list of proposed goals
                region: the attention region
        """
        ...


class LearningModule(
    RuntimeLearningModule, Snapshotable, ExperimentLearningModule, metaclass=abc.ABCMeta
):
    ###
    # Methods that interact with the experiment
    ###

    @abc.abstractmethod
    def reset_stm(self) -> None:
        pass

    @abc.abstractmethod
    def fixme_reset_ground_truth(
        self, primary_target: PrimaryTarget | None = None
    ) -> None:
        pass

    @abc.abstractmethod
    def update_ltm_from_stm(self) -> None:
        pass

    @abc.abstractmethod
    def fixme_update_ground_truth(self) -> None:
        pass

    @abc.abstractmethod
    def set_experiment_mode(self, mode: ExperimentMode) -> None:
        pass

    @abc.abstractmethod
    def receive_votes(self, votes: Collection[Any]) -> None:
        pass

    @abc.abstractmethod
    def send_out_vote(self) -> Any:
        pass

    @abc.abstractmethod
    def propose_goals(self) -> list[Goal]:
        pass

    @abc.abstractmethod
    def propose_region(self) -> AttentionRegion:
        pass

    @abc.abstractmethod
    def get_output(self) -> Message | None:
        pass

    @abc.abstractmethod
    def init_from_ltm(self) -> None:
        pass

    ###
    # Saving, loading
    ###

    @abc.abstractmethod
    def state_dict(self) -> Memento:
        pass

    @abc.abstractmethod
    def load_state_dict(self, memento: Memento) -> None:
        pass


class LMMemory(Snapshotable, metaclass=abc.ABCMeta):
    """Like a long-term memory storing all the knowledge an LM has."""

    @abc.abstractmethod
    def update_memory(
        self,
        locations: npt.NDArray[np.float64],
        features: dict[str, dict[str, npt.NDArray[np.float64]]],
        graph_id: str,
        object_location_rel_body: npt.NDArray[np.float64],
        location_rel_model: npt.NDArray[np.float64],
        object_rotation: Rotation | None,
        pose_vector_types: dict[str, type[SurfacePoseVectors | OrientationMatrix]],
    ) -> None:
        """Update models stored in memory given an episode's observations.

        Args:
            locations: Observed locations, one row per step, in body coordinates.
            features: Nested dict, input channel -> feature name -> array with one
                row per step.
            graph_id: ID of the recognized object.
            object_location_rel_body: Detected location of the object relative to
                the body.
            location_rel_model: Location of the last observation relative to the
                object model.
            object_rotation: Rotation of the object relative to the world.
            pose_vector_types: Map from input channel name to pose vector type.
        """
        pass

    ###
    # Saving, loading
    ###

    @abc.abstractmethod
    def state_dict(self) -> Memento:
        pass

    @abc.abstractmethod
    def load_state_dict(self, memento: Memento) -> None:
        pass


class ObjectModel(metaclass=abc.ABCMeta):
    """Model of an object. Is stored in Memory and used by LM."""

    @abc.abstractmethod
    def build_model(self, observations):
        """Build a new model."""
        pass

    @abc.abstractmethod
    def update_model(self, observations):
        """Update an existing model with new observations."""
        pass


class GoalGenerator(metaclass=abc.ABCMeta):
    """Generate goals that other learning modules and motor-systems will attempt.

    Generate goals potentially (in the case of LMs) by outputting their own
    sub-goals. Provides a mechanism for implementing hierarchical action policies
    that are informed by world models/hypotheses.
    """

    @abc.abstractmethod
    def set_driving_goal(self):
        """Set the driving goal.

        e.g., from a human operator or a high-level LM.
        """
        pass

    @abc.abstractmethod
    def output_goals(self) -> list[Goal]:
        """Return output goals."""
        pass

    @abc.abstractmethod
    def step(self, ctx: RuntimeContext, observations: Observations):
        """Called on each step of the LM to which the GSG belongs."""
        pass


class SensorModule(ResettableSensorModule, metaclass=abc.ABCMeta):
    @abc.abstractmethod
    def state_dict(self) -> Memento:
        pass

    @abc.abstractmethod
    def update_state(self, agent: AgentState) -> None:
        pass

    @abc.abstractmethod
    def step(
        self,
        ctx: RuntimeContext,
        observation: SensorObservation,
        motor_only_step: bool = False,
    ) -> Message | None:
        pass

    def propose_goals(self) -> Collection[Goal]:
        return []

    def propose_region(self) -> AttentionRegion:
        return AttentionRegion.empty()

    @abc.abstractmethod
    def reset(self) -> None:
        pass
