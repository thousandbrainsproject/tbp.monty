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

import copy
import logging
from collections.abc import Collection, Sequence

from tbp.monty import telemetry
from tbp.monty.attention.attention_system import (
    AttentionSystem,
    NoopAttentionSystem,
)
from tbp.monty.cmp import AttentionRegion, Goal, Location, Message
from tbp.monty.experiment.primary_target import PrimaryTarget
from tbp.monty.frameworks.actions.actions import Action
from tbp.monty.frameworks.environments.environment import SemanticID
from tbp.monty.frameworks.experiments.mode import ExperimentMode
from tbp.monty.frameworks.models.abstract_monty_classes import (
    LearningModule,
    Monty,
    Observations,
    RuntimeContext,
    SensorModule,
)
from tbp.monty.frameworks.models.motor_system import MotorSystem
from tbp.monty.frameworks.models.motor_system_state import ProprioceptiveState
from tbp.monty.memento import Memento

__all__ = ["MontyBase"]

logger = logging.getLogger(__name__)
telemeter = telemetry.getTelemeter(__name__)


class MontyBase(Monty):
    _lm_contexts: dict[tuple[str, str], Message]
    """Buffer for context messages.

    The key is a tuple of (sender ID, receiver ID) to facilitate point-to-point
    messaging.
    """
    _lm_context_inputs: dict[str, Collection[str]]
    """Context input mapping keyed by the receiving learning module ID.

    The value is a collection of sender IDs that are connected to the receiving
    learning module.
    """
    _lm_goals: dict[str, Collection[Goal]]
    """Buffer for goals keyed by the sending learning module ID."""
    _lm_percepts: dict[str, Message]
    """Buffer for percept messages keyed by the sending learning module ID."""
    _lm_percept_inputs: dict[str, Collection[str]]
    """Percept input mapping keyed by the receiving learning module ID.

    The value is a collection of sender IDs that are connected to the receiving
    learning module.
    """
    _lm_regions: dict[str, AttentionRegion]
    """Buffer for attention regions keyed by the sending learning module ID."""
    _lm_votes: dict[str, Collection[Message]]
    """Buffer for vote messages keyed by the sending learning module ID."""
    _lm_vote_inputs: dict[str, Collection[str]]
    """Vote input mapping keyed by the receiving learning module ID.

    The value is a collection of sender IDs that are connected to the receiving
    learning module.
    """
    _ms_percept: Message | None
    """Buffer for the single percept that the motor system needs to step with."""
    _recurrent_steps: int = 1
    """Number of learning module recurrent steps."""
    _sm_goals: dict[str, Collection[Goal]]
    """Buffer for goals keyed by the sending sensor module ID."""
    _sm_locations: dict[str, Location]
    """Buffer for location messages keyed by the sending sensor module ID."""
    _sm_location_inputs: dict[str, Collection[str]]
    """Location input mapping keyed by the receiving learning module ID.

    The value is a collection of sender IDs that are connected to the receiving
    learning module.
    """
    _sm_percepts: dict[str, Message]
    """Buffer for percept messages keyed by the sending sensor module ID."""
    _sm_percept_inputs: dict[str, Collection[str]]
    """Percept input mapping keyed by the receiving learning module ID.

    The value is a collection of sender IDs that are connected to the receiving
    learning module.
    """
    _sm_regions: dict[str, AttentionRegion]
    """Buffer for attention regions keyed by the sending sensor module ID."""

    def __init__(
        self,
        sensor_modules: Sequence[SensorModule],
        learning_modules: Sequence[LearningModule],
        motor_system: MotorSystem,
        sm_to_agent_dict: dict[str, str],
        sm_to_lm_matrix: Sequence[Sequence[int]],
        lm_to_lm_matrix: Sequence[Sequence[int]] | None,
        lm_to_lm_vote_matrix: Sequence[Sequence[int]] | None,
        attention_system: AttentionSystem | None = None,
        recurrent_steps: int = 1,
    ) -> None:
        """Initialize the base class.

        Args:
            sensor_modules: list of sensor modules
            learning_modules: list of learning modules
            motor_system: class instance that aggregates proposed motor outputs
                of learning modules and decides next action. Conceptually, this is
                the subcortical motor area.
            sm_to_agent_dict: dictionary mapping each sensor module id to the
                list of agents it receives input from. This is to simulate
                columns with wide receptive fields that receive input from multiple
                sensors. TODO: Do we still need this?
            sm_to_lm_matrix: nested array that governs which sensor modules a
                learning module will receive input from, such that
                learning_modules[sm_to_lm_matrix[i][j]] is the jth sensor module
                that learning module i receives input from. For now, assume 1:1 mapping.
                Technically, this is a coupling matrix, but since it is sparse, the
                argument format is an array of arrays.
            lm_to_lm_matrix: just like sm_to_lm_matrix, but describes coupling
                between learning modules where one lms output becomes another lms input.
                The output of an lm needs to be the same format as its input.
            lm_to_lm_vote_matrix: describes lateral coupling between learning
                modules. This matrix is used for voting. Assumes no lateral voting if
                `None` is passed.
            attention_system: The attention system to be used.
                If `None`, a NoopAttentionSystem will be used.

        Raises:
            ValueError: If `sm_to_lm_matrix` is not defined
            ValueError: If the lengths of `learning_modules` and `sm_to_lm_matrix`
                do not match
            ValueError: If the keys of `sm_to_agent_dict` do not match the
                `sensor_module_id`s of `sensor_modules`
        """
        # Basic instance attributes
        self.sensor_modules = sensor_modules
        self.learning_modules = learning_modules
        self.motor_system = motor_system
        self.sm_to_agent_dict = sm_to_agent_dict
        self.sm_to_lm_matrix = sm_to_lm_matrix
        self.lm_to_lm_matrix = lm_to_lm_matrix
        self.lm_to_lm_vote_matrix = lm_to_lm_vote_matrix

        # Counters, logging, default step_type
        self.step_type = "matching_step"
        self.experiment_mode: ExperimentMode | None = (
            None  # initialize to neither training nor testing
        )

        if self.sm_to_lm_matrix is None:
            raise ValueError("sm_to_lm_matrix must be defined")

        # Validate number of learning modules
        lm_len = len(self.learning_modules)
        if lm_len != len(self.sm_to_lm_matrix):
            raise ValueError(
                "The lengths of learning_modules and sm_to_lm_matrix must match"
            )

        if self.lm_to_lm_vote_matrix is not None and lm_len != len(
            self.lm_to_lm_vote_matrix
        ):
            raise ValueError(
                "The lengths of learning_modules and lm_to_lm_vote_matrix must match"
            )

        # Check that every sensor module is assigned to an agent.
        sm_ids = [sm.sensor_module_id for sm in self.sensor_modules]
        if set(sm_ids) != set(self.sm_to_agent_dict.keys()):
            raise ValueError(
                "sm_to_agent_dict must contain exactly one key for each "
                "sensor_module id; no more, no less!"
            )

        self._actions: list[Action] = []
        self._goals: list[Goal] = []
        self._attention_system = (
            NoopAttentionSystem() if attention_system is None else attention_system
        )

        self._lm_contexts = {}
        self._lm_context_inputs = {}  # TODO: populate top-down connectivity
        self._lm_goals = {}
        self._lm_percepts = {}
        self._lm_percept_inputs = {}
        for lm_send_indx, lm_receive_indices in enumerate(self.lm_to_lm_matrix or []):
            self._lm_percept_inputs[
                self.learning_modules[lm_send_indx].learning_module_id
            ] = [
                self.learning_modules[lm_receive_idx].learning_module_id
                for lm_receive_idx in lm_receive_indices
            ]
        self._lm_regions = {}
        self._lm_votes = {}
        self._lm_vote_inputs = {}
        for lm_send_indx, lm_receive_indices in enumerate(
            self.lm_to_lm_vote_matrix or []
        ):
            self._lm_vote_inputs[
                self.learning_modules[lm_send_indx].learning_module_id
            ] = [
                self.learning_modules[lm_receive_idx].learning_module_id
                for lm_receive_idx in lm_receive_indices
            ]
        self._ms_percept = None
        self._recurrent_steps = recurrent_steps
        self._sm_goals = {}
        self._sm_locations = {}
        self._sm_location_inputs = {}
        for lm_idx, sm_indices in enumerate(self.sm_to_lm_matrix):
            self._sm_location_inputs[
                self.learning_modules[lm_idx].learning_module_id
            ] = [self.sensor_modules[sm_idx].sensor_module_id for sm_idx in sm_indices]
        self._sm_percepts = {}
        self._sm_percept_inputs = copy.deepcopy(self._sm_location_inputs)
        self._sm_regions = {}

    def step(
        self,
        ctx: RuntimeContext,
        observations: Observations,
        proprioceptive_state: ProprioceptiveState,
    ) -> list[Action]:
        # If we're performing a "motor only" step, the normal step logic is skipped.
        if self.is_motor_only_step:
            logger.debug("Performing a motor-only step")
            return self.motor_only_step(ctx, observations, proprioceptive_state)

        # For the base class, just use matching step. Note that matching_step and
        # exploratory_step are fully implemented by the abstract class.
        if self.step_type == "matching_step":
            return self._matching_step(ctx, observations, proprioceptive_state)
        if self.step_type == "exploratory_step":
            return self._exploratory_step(ctx, observations, proprioceptive_state)

        raise ValueError(f"step type {self.step_type} not found in base monty")

    def step_sensor_modules(
        self,
        ctx: RuntimeContext,
        observations: Observations,
        proprioceptive_state: ProprioceptiveState,
    ) -> None:
        self._ms_percept = None
        self._sm_goals.clear()
        self._sm_locations.clear()
        self._sm_percepts.clear()
        self._sm_regions.clear()
        for idx, sensor_module in enumerate(self.sensor_modules):
            first_sensor_module = idx == 0
            raw_obs = self.get_observations(
                observations, sensor_module.sensor_module_id
            )
            # TODO: To get rid of agent access here, we need to make
            # proprioceptive_state a flat data structure where they keys are agent
            # IDs and sensor IDs. Also, sensor module should be given only its
            # proprioceptive state.
            agent_id = self.sm_to_agent_dict[sensor_module.sensor_module_id]
            agent_state = proprioceptive_state[agent_id]
            sensor_module.update_state(agent_state)
            sm_output = sensor_module.step(ctx, raw_obs, self.is_motor_only_step)
            self._sm_goals[sensor_module.sensor_module_id] = (
                sensor_module.propose_goals()  # TODO: return goals in step()
            )
            self._sm_regions[sensor_module.sensor_module_id] = (
                sensor_module.propose_region()  # TODO: return regions in step()
            )
            if first_sensor_module:
                self._ms_percept = sm_output
            if sm_output is not None and sm_output.pass_message:
                # We have a message and it should be processed by an LM
                if sm_output.location is not None and sm_output.process_features_in_lm:
                    # Message contains location, split into new Location message
                    self._sm_locations[sensor_module.sensor_module_id] = Location(
                        location=sm_output.location,
                        sender_id=sm_output.sender_id,
                        sender_type=sm_output.sender_type,
                    )
                if sm_output.process_features_in_lm:
                    # Message contains features to be processed by LM
                    self._sm_percepts[sensor_module.sensor_module_id] = sm_output

    def attention_filter_percepts(self) -> None:
        regions = list(self._sm_regions.values())
        self._sm_percepts = self._attention_system.filter_sm_percepts(
            self._sm_percepts, regions
        )

    def path_integrate(self) -> None:
        for lm in self.learning_modules:
            sensor_module_ids = self._sm_location_inputs.get(lm.learning_module_id, [])
            locations: list[Location] = []
            for sensor_module_id in sensor_module_ids:
                location = self._sm_locations.get(sensor_module_id)
                if location is not None:
                    locations.append(location)
            if locations:
                lm.path_integrate(locations)

    def learning_modules_receive(
        self, ctx: RuntimeContext, include_sm_percepts: bool = False
    ) -> None:
        for lm in self.learning_modules:
            sm_percepts: list[Message] | None = None
            if include_sm_percepts:
                sensor_module_ids = self._sm_percept_inputs.get(
                    lm.learning_module_id, []
                )
                sm_percepts = []
                for sensor_module_id in sensor_module_ids:
                    percept = self._sm_percepts.get(sensor_module_id)
                    if percept is not None:
                        sm_percepts.append(percept)

            learning_module_ids = self._lm_percept_inputs.get(lm.learning_module_id, [])
            lm_percepts: list[Message] = []
            for lm_id in learning_module_ids:
                percept = self._lm_percepts.get(lm_id)
                if percept is not None:
                    lm_percepts.append(percept)

            learning_module_ids = self._lm_context_inputs.get(lm.learning_module_id, [])
            lm_contexts: list[Message] = []
            for lm_id in learning_module_ids:
                context = self._lm_contexts.get((lm_id, lm.learning_module_id))
                if context is not None:
                    lm_contexts.append(context)

            learning_module_ids = self._lm_vote_inputs.get(lm.learning_module_id, [])
            lm_votes: list[Message] = []
            for lm_id in learning_module_ids:
                votes = self._lm_votes.get(lm_id)
                if votes is not None:
                    lm_votes.extend(votes)

            lm.receive(ctx, sm_percepts, lm_percepts, lm_contexts, lm_votes)

    def learning_modules_message(self, ctx: RuntimeContext) -> None:
        self._lm_contexts.clear()
        self._lm_percepts.clear()
        self._lm_votes.clear()
        self._lm_goals.clear()
        self._lm_regions.clear()
        for lm in self.learning_modules:
            (contexts, percept, votes, goals, region) = lm.message(ctx)
            for input_channel, context in contexts:
                # point-to-point messages are keyed (sender_id, receiver_id)
                self._lm_contexts[(lm.learning_module_id, input_channel)] = context
            if percept is not None:
                # single broadcast message keyed by sender_id
                self._lm_percepts[lm.learning_module_id] = percept
            if votes:
                # multiple broadcast messages keyed by sender_id
                # TODO: this should probably be point-to-point?
                self._lm_votes[lm.learning_module_id] = votes
            if goals:
                # multiple broadcast messages keyed by sender_id
                self._lm_goals[lm.learning_module_id] = goals
            self._lm_regions[lm.learning_module_id] = region

    def step_motor_system(
        self,
        ctx: RuntimeContext,
        observations: Observations,
        proprioceptive_state: ProprioceptiveState,
    ) -> list[Action]:
        goals: list[Goal] = []
        for lm_goals in self._lm_goals.values():
            if lm_goals:
                goals.extend(lm_goals)
        return self.motor_system(
            ctx,
            observations,
            proprioceptive_state,
            self._ms_percept,
            goals,
        )

    def aggregate_sensory_inputs(self) -> None:
        # Aggregate LM outputs here to be input to higher level LM at next step
        learning_module_outputs = []
        for learning_module in self.learning_modules:
            lm_out = learning_module.get_output()
            learning_module_outputs.append(lm_out)
        self.learning_module_outputs = learning_module_outputs

    def motor_only_step(
        self,
        ctx: RuntimeContext,
        observations: Observations,
        proprioceptive_state: ProprioceptiveState,
    ) -> list[Action]:
        self.step_sensor_modules(ctx, observations, proprioceptive_state)

        # For each of the learning modules, update the list of processed
        # steps, and the stepwise target object
        for ii in range(len(self.learning_modules)):
            self.learning_modules[ii].add_lm_processing_to_buffer_stats(
                lm_processed=False
            )
            self.learning_modules[ii].stepwise_targets_list.append(
                self.learning_modules[ii].stepwise_target_object
            )
        return self.step_motor_system(ctx, observations, proprioceptive_state)

    def deal_with_time_out(self) -> None:
        """Call any functions and logging in case of a time out."""
        pass

    def _step_learning_modules(self, ctx: RuntimeContext):
        for i in range(len(self.learning_modules)):
            sensory_inputs = self._collect_inputs_to_lm(i)
            getattr(self.learning_modules[i], self.step_type)(ctx, sensory_inputs)

    def _collect_inputs_to_lm(self, lm_id: int) -> list[Message]:
        """Use sm_to_lm_matrix and lm_to_lm_matrix to collect inputs to LM i.

        Args:
            lm_id: Index of receiving LM to collect inputs to.

        Returns:
            Sensory inputs to the LM.
        """
        learning_module_id = self.learning_modules[lm_id].learning_module_id
        sensor_module_ids = self._sm_percept_inputs.get(learning_module_id)
        sensory_inputs_from_sms = []
        if sensor_module_ids is not None:
            for sensor_module_id in sensor_module_ids:
                message = (
                    self._sm_percepts.get(sensor_module_id)
                    if sensor_module_id is not None
                    else None
                )
                if message is not None:
                    sensory_inputs_from_sms.append(message)
        if self.lm_to_lm_matrix is not None:
            sensory_inputs_from_lms = [
                self.learning_module_outputs[j] for j in self.lm_to_lm_matrix[lm_id]
            ]
        else:
            sensory_inputs_from_lms = []
        # Combine sensory inputs from SMs and LMs to LM i
        return self._combine_inputs(sensory_inputs_from_sms, sensory_inputs_from_lms)

    def _combine_inputs(
        self, inputs_from_sms: Sequence[Message], inputs_from_lms: Sequence[Message]
    ) -> list[Message]:
        """Combine all inputs to an LM into one list of Messages.

        An LM only receives input from another LM if it also receives input from
        an SM. This makes sure that we keep a coarser resolution in the higher
        level LM.
        TODO H: Is this how we want to solve this? May want to change this in the future
        allowing high-level LMs that are not connected to SMs.

        TODO H: Take into account distance from center of receiving LMs RF. To do that
        in a good way, combine_input or LM selection may have to become part of LM class

        Args:
            inputs_from_sms: Sequence of Messages from SMs.
            inputs_from_lms: Sequence of Messages from LMs.

        Returns:
            Combined list of Messages from all inputs with interesting features.
            If there are no inputs or none of them are deemed interesting (i.e. off
            object or low confidence LM) this returns an empty list.
        """
        combined_inputs = [
            inputs_from_sms[i]
            for i in range(len(inputs_from_sms))
            if inputs_from_sms[i].pass_message
        ]
        if len(combined_inputs) == 0:
            # If we have no sensory input, we also don't use LM input
            return combined_inputs

        for lm_input in inputs_from_lms:
            if lm_input.pass_message:
                combined_inputs.append(lm_input)
        return combined_inputs

    def _vote(self):
        if self.lm_to_lm_vote_matrix is not None:
            # Send out votes
            votes_per_lm = []
            for i in range(len(self.learning_modules)):
                votes_per_lm.append(self.learning_modules[i].send_out_vote())
            # Receive votes
            for i in range(len(self.learning_modules)):
                voting_data = [votes_per_lm[j] for j in self.lm_to_lm_vote_matrix[i]]
                self.learning_modules[i].receive_votes(voting_data)

    def _pass_goals(self) -> None:
        """Pass goals between learning modules.

        Currently we just aggregate these for later passing to the (single) motor
        system.

        TODO M implement more complex, hierarchical passing of goals.
        """
        self._goals = []  # NB we reset these at each step to ensure the goals
        # do not persist unless this is expected by the GSGs. NOTE we may need
        # to revisit this with heterarchy if we have some LMs that are being stepped
        # at higher frequencies than others.
        # Note: self._goals does not get reset here during motor-only steps. This
        # means goals can get sent to the motor system that were proposed in the last
        # non-motor-only step.

        for lm in self.learning_modules:
            goals = lm.propose_goals()
            self._goals.extend(goals)
        for sm in self.sensor_modules:
            goals = sm.propose_goals()
            self._goals.extend(goals)

        regions = [sm.propose_region() for sm in self.sensor_modules]
        regions.extend([lm.propose_region() for lm in self.learning_modules])

        self._goals = self._attention_system.step(self._goals, regions)

    def _step_motor_system(
        self,
        ctx: RuntimeContext,
        observations: Observations,
        proprioceptive_state: ProprioceptiveState,
    ) -> None:
        self._actions = self.motor_system(
            ctx,
            observations,
            proprioceptive_state,
            self._ms_percept,
            self._goals,
        )

    ###
    # Methods (other than step) that interact with the experiment
    ###

    def set_experiment_mode(self, mode: ExperimentMode) -> None:
        self.experiment_mode = mode
        self.step_type = "matching_step"
        for lm in self.learning_modules:
            lm.set_experiment_mode(mode)

    def reset(self) -> None:
        # TODO: move most (all?) of this logic to Experiment
        self.switch_to_matching_step()
        for lm in self.learning_modules:
            lm.reset_stm()

        for sm in self.sensor_modules:
            sm.reset()

        self.motor_system.reset()
        self._goals = []
        self._attention_system.reset()

    def snapshot(self) -> Memento:
        memo = {}
        lm_dict = {
            lm.learning_module_id: lm.state_dict() for lm in self.learning_modules
        }
        memo["lm_dict"] = copy.deepcopy(lm_dict)
        return memo

    def restore(self, memo: Memento) -> None:
        lm_dict = memo["lm_dict"]
        # TODO: this is a weak compatibility check, make it stronger.
        if len(lm_dict) != len(self.learning_modules):
            raise ValueError("Incompatible Memento (different number of LMs)")
        for lm in self.learning_modules:
            m: Memento = lm_dict[lm.learning_module_id]
            lm.load_state_dict(copy.deepcopy(m))

    def fixme_set_ground_truth(
        self,
        primary_target: PrimaryTarget | None = None,
        semantic_id_to_label: dict[SemanticID, str] | None = None,
    ) -> None:
        pass

    def update_ltm(self) -> None:
        # At the end of an episode we ask each learning module
        # to update their long-term memory from their short-term buffer.
        for lm in self.learning_modules:
            lm.update_ltm_from_stm()
            lm.fixme_update_ground_truth()

    ###
    # Methods for saving and loading
    ###

    def load_state_dict(self, memento: Memento) -> None:
        assert len(memento["lm_dict"]) == len(self.learning_modules)
        lm_counter = 0
        lm_dict = memento["lm_dict"]
        for lm_key in lm_dict:
            self.learning_modules[lm_counter].load_state_dict(lm_dict[lm_key])
            lm_counter = lm_counter + 1

    def state_dict(self) -> Memento:
        lm_dict = {
            i: module.state_dict() for i, module in enumerate(self.learning_modules)
        }
        sm_dict = {
            i: module.state_dict() for i, module in enumerate(self.sensor_modules)
        }
        motor_system_dict = self.motor_system.state_dict()
        attention_system_dict = self._attention_system.state_dict()

        return dict(
            lm_dict=lm_dict,
            sm_dict=sm_dict,
            motor_system_dict=motor_system_dict,
            lm_to_lm_matrix=self.lm_to_lm_matrix,
            lm_to_lm_vote_matrix=self.lm_to_lm_vote_matrix,
            sm_to_lm_matrix=self.sm_to_lm_matrix,
            attention_system_dict=attention_system_dict,
        )

    ###
    # Helper methods for methods that specify the algorithm
    ###

    def get_observations(self, observations, sensor_module_id):
        """Get observations from all agents pertaining to a single sensor module.

        Observations are returned in the format
            {"agent_1":
                {"sm_1":
                    {"rgba": data,
                     "depth": data
                     "semantic": data}
                }
                {"sm_2":
                    {"rgba": data,
                    ...
                    }
                }
                ...
            "agent_2":
                {"sm_3":
                    {"rgba": data,
                    ...
                    }
                }
                ...
            ...
            "agent_n":
                {"sm_k":
                    {"rgba": data,
                    ...
                    }
                }
            }

        Returns:
            Observations from all agents pertaining to a single sensor module.
        """
        # the agent (actuator) this sensor is attached to
        agent_id = self.sm_to_agent_dict[sensor_module_id]
        agent_obs = observations[agent_id]
        return agent_obs[sensor_module_id]

    @property
    def is_motor_only_step(self) -> bool:
        return self.motor_system.motor_only_step

    def switch_to_matching_step(self) -> None:
        self.step_type = "matching_step"
        logger.debug("Going into matching mode")

    def switch_to_exploratory_step(self):
        self.step_type = "exploratory_step"
