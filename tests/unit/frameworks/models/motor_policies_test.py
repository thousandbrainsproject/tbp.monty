# Copyright 2025-2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import cast
from unittest.mock import Mock, patch, sentinel

import numpy as np
import numpy.typing as npt
import quaternion as qt
from hypothesis import given
from hypothesis import strategies as st
from unittest_parametrize import ParametrizedTestCase, parametrize

from tbp.monty.cmp import Goal, Message
from tbp.monty.context import RuntimeContext
from tbp.monty.frameworks.actions.action_samplers import UniformlyDistributedSampler
from tbp.monty.frameworks.actions.actions import (
    Action,
    ActionJSONEncoder,
    LookDown,
    LookUp,
    MoveToSurface,
    SetAgentPose,
    SetSensorRotation,
    SlideAlongSurface,
    TurnLeft,
    TurnRight,
)
from tbp.monty.frameworks.agents import AgentID
from tbp.monty.frameworks.models.abstract_monty_classes import Observations
from tbp.monty.frameworks.models.motor_policies import (
    InformedPolicyRandomWalk,
    JumpToGoal,
    MotorPolicyResult,
    PolicyStatus,
    PredefinedPolicy,
    SurfacePolicy,
    SurfacePolicyCurvatureInformed,
)
from tbp.monty.frameworks.models.motor_system_state import (
    AgentState,
    MotorSystemState,
    SensorState,
)
from tbp.monty.frameworks.sensors import SensorID
from tbp.monty.frameworks.utils.spatial_arithmetics import normalize
from tbp.monty.geometry import Rotation, SurfaceNormal, SurfacePoseVectors
from tbp.monty.math import DEFAULT_TOLERANCE, VectorXYZ
from tests.unit.frameworks.models.fakes.cmp import FakeMessage
from tests.unit.frameworks.utils.spatial_arithmetics_test import (
    nonzero_magnitude_vectors,
    quaternions,
    vectors_3d,
)

AGENT_ID = AgentID("agent_id_0")
DEFAULT_SURFACE_NORMAL = SurfaceNormal(np.array([1.0, 0.0, 0.0]))
DISPLACEMENT_SCALING = 1.5


DESIRED_OBJECT_DISTANCE = 0.025
"""The distance the surface policy asks the environment to hold from the surface."""

MIN_OBJECT_COVERAGE = 0.1
"""Below this fraction of the patch on the object, the policy treats it as lost."""

EDGE_OBJECT_COVERAGE = 0.2
"""Below this fraction, the policy shortens its slide in proportion to coverage."""

FULL_SLIDE_OBJECT_COVERAGE = 0.75
"""From this fraction on, the policy slides the full distance."""

slide_distances = st.floats(min_value=0.001, max_value=0.1)


class SurfacePolicyTest(unittest.TestCase):
    @given(
        object_coverage=st.floats(
            min_value=0.0, max_value=MIN_OBJECT_COVERAGE, exclude_max=True
        )
    )
    @patch(
        "tbp.monty.frameworks.models.motor_policies.SurfacePolicy._slide_along_surface"
    )
    def test_returns_move_to_surface_given_object_not_in_view(
        self,
        slide_along_surface_mock: Mock,
        object_coverage: float,
    ) -> None:
        policy = SurfacePolicy(
            alpha=0.1,
            desired_object_distance=DESIRED_OBJECT_DISTANCE,
            action_sampler=Mock(),
            agent_id=AGENT_ID,
        )
        percept = Mock()
        percept.get_feature_by_name.return_value = object_coverage

        result = policy(
            ctx=Mock(),
            observations=Mock(),
            state=MotorSystemState(),
            percept=percept,
            goal=None,
        )

        slide_along_surface_mock.assert_not_called()
        self.assertEqual(
            [dict(action) for action in result.actions],
            [
                dict(
                    MoveToSurface(
                        agent_id=AGENT_ID, surface_distance=DESIRED_OBJECT_DISTANCE
                    )
                )
            ],
        )

    @given(object_coverage=st.floats(min_value=MIN_OBJECT_COVERAGE, max_value=1.0))
    @patch(
        "tbp.monty.frameworks.models.motor_policies.SurfacePolicy._slide_along_surface"
    )
    def test_returns_slide_along_surface_given_object_in_view(
        self,
        slide_along_surface_mock: Mock,
        object_coverage: float,
    ) -> None:
        policy = SurfacePolicy(
            alpha=0.1,
            desired_object_distance=DESIRED_OBJECT_DISTANCE,
            action_sampler=Mock(),
            agent_id=AGENT_ID,
        )
        percept = Mock()
        percept.get_feature_by_name.return_value = object_coverage
        slide_along_surface_mock.return_value = sentinel.slide_along_surface

        result = policy(
            ctx=sentinel.ctx,
            observations=Mock(),
            state=sentinel.state,
            percept=percept,
            goal=None,
        )

        slide_along_surface_mock.assert_called_once_with(
            sentinel.ctx, sentinel.state, percept
        )
        self.assertEqual(result.actions, [sentinel.slide_along_surface])

    @given(object_coverage=st.floats(min_value=0.0, max_value=1.0))
    @patch(
        "tbp.monty.frameworks.models.motor_policies.SurfacePolicy._slide_along_surface"
    )
    def test_returns_move_to_surface_once_after_successful_jump(
        self,
        slide_along_surface_mock: Mock,
        object_coverage: float,
    ) -> None:
        policy = SurfacePolicy(
            alpha=0.1,
            desired_object_distance=DESIRED_OBJECT_DISTANCE,
            action_sampler=Mock(),
            agent_id=AGENT_ID,
        )
        percept = Mock()
        percept.get_feature_by_name.return_value = object_coverage
        on_surface_percept = Mock()
        on_surface_percept.get_feature_by_name.return_value = 1.0
        slide_along_surface_mock.return_value = sentinel.slide_along_surface
        policy._handle_successful_jump()

        after_jump = policy(
            ctx=Mock(),
            observations=Mock(),
            state=MotorSystemState(),
            percept=percept,
            goal=None,
        )
        after_moving_to_surface = policy(
            ctx=Mock(),
            observations=Mock(),
            state=MotorSystemState(),
            percept=on_surface_percept,
            goal=None,
        )

        self.assertEqual(
            [dict(action) for action in after_jump.actions],
            [
                dict(
                    MoveToSurface(
                        agent_id=AGENT_ID, surface_distance=DESIRED_OBJECT_DISTANCE
                    )
                )
            ],
        )
        self.assertEqual(
            after_moving_to_surface.actions, [sentinel.slide_along_surface]
        )

    @given(object_coverage=st.floats(min_value=0.0, max_value=1.0))
    @patch(
        "tbp.monty.frameworks.models.motor_policies.SurfacePolicy._slide_along_surface"
    )
    def test_keeps_returned_action_as_last_surface_policy_action(
        self,
        slide_along_surface_mock: Mock,
        object_coverage: float,
    ) -> None:
        policy = SurfacePolicy(
            alpha=0.1,
            desired_object_distance=DESIRED_OBJECT_DISTANCE,
            action_sampler=Mock(),
            agent_id=AGENT_ID,
        )
        percept = Mock()
        percept.get_feature_by_name.return_value = object_coverage
        slide_along_surface_mock.return_value = sentinel.slide_along_surface

        result = policy(
            ctx=Mock(),
            observations=Mock(),
            state=MotorSystemState(),
            percept=percept,
            goal=None,
        )

        self.assertIs(policy.last_surface_policy_action, result.actions[0])

    @patch(
        "tbp.monty.frameworks.models.motor_policies.SurfacePolicy._goal_driven_actions"
    )
    def test_returns_goal_driven_result_given_goal_driven_actions_are_in_use(
        self,
        goal_driven_actions_mock: Mock,
    ) -> None:
        policy = SurfacePolicy(
            alpha=0.1,
            desired_object_distance=DESIRED_OBJECT_DISTANCE,
            action_sampler=Mock(),
            agent_id=AGENT_ID,
            use_goal_driven_actions=True,
        )
        goal_driven_actions_mock.return_value = sentinel.goal_driven_result

        result = policy(
            ctx=Mock(),
            observations=sentinel.observations,
            state=sentinel.state,
            percept=Mock(),
            goal=sentinel.goal,
        )

        goal_driven_actions_mock.assert_called_once_with(
            sentinel.observations, sentinel.state, sentinel.goal
        )
        self.assertIs(result, sentinel.goal_driven_result)


class SlideAlongSurfaceTest(unittest.TestCase):
    @patch(
        "tbp.monty.frameworks.models.motor_policies.SurfacePolicy.tangential_direction"
    )
    def test_calls_tangential_direction(self, tangential_direction_mock: Mock) -> None:
        policy = SurfacePolicy(
            alpha=0.1,
            desired_object_distance=DESIRED_OBJECT_DISTANCE,
            action_sampler=Mock(),
            agent_id=AGENT_ID,
        )
        percept = Mock()
        percept.get_feature_by_name.return_value = 1.0
        tangential_direction_mock.return_value = sentinel.direction

        action = policy._slide_along_surface(sentinel.ctx, sentinel.state, percept)

        tangential_direction_mock.assert_called_once_with(
            sentinel.ctx, sentinel.state, percept
        )
        self.assertIs(action.direction, sentinel.direction)

    @given(
        slide_distance=slide_distances,
        object_coverage=st.floats(min_value=FULL_SLIDE_OBJECT_COVERAGE, max_value=1.0),
    )
    @patch(
        "tbp.monty.frameworks.models.motor_policies.SurfacePolicy.tangential_direction"
    )
    def test_returns_slide_of_slide_distance_given_object_fills_view(
        self,
        tangential_direction_mock: Mock,
        slide_distance: float,
        object_coverage: float,
    ) -> None:
        policy = SurfacePolicy(
            alpha=0.1,
            desired_object_distance=DESIRED_OBJECT_DISTANCE,
            slide_distance=slide_distance,
            action_sampler=Mock(),
            agent_id=AGENT_ID,
        )
        percept = Mock()
        percept.get_feature_by_name.return_value = object_coverage
        tangential_direction_mock.return_value = sentinel.direction

        action = policy._slide_along_surface(Mock(), Mock(), percept)

        self.assertEqual(
            dict(action),
            dict(
                SlideAlongSurface(
                    agent_id=AGENT_ID,
                    distance=slide_distance,
                    direction=sentinel.direction,
                    surface_distance=DESIRED_OBJECT_DISTANCE,
                )
            ),
        )

    @given(
        slide_distance=slide_distances,
        object_coverage=st.floats(
            min_value=EDGE_OBJECT_COVERAGE,
            max_value=FULL_SLIDE_OBJECT_COVERAGE,
            exclude_max=True,
        ),
    )
    @patch(
        "tbp.monty.frameworks.models.motor_policies.SurfacePolicy.tangential_direction"
    )
    def test_returns_slide_of_quarter_slide_distance_given_object_near_edge(
        self,
        tangential_direction_mock: Mock,
        slide_distance: float,
        object_coverage: float,
    ) -> None:
        policy = SurfacePolicy(
            alpha=0.1,
            desired_object_distance=DESIRED_OBJECT_DISTANCE,
            slide_distance=slide_distance,
            action_sampler=Mock(),
            agent_id=AGENT_ID,
        )
        percept = Mock()
        percept.get_feature_by_name.return_value = object_coverage
        tangential_direction_mock.return_value = sentinel.direction

        action = policy._slide_along_surface(Mock(), Mock(), percept)

        self.assertEqual(
            dict(action),
            dict(
                SlideAlongSurface(
                    agent_id=AGENT_ID,
                    distance=slide_distance / 4,
                    direction=sentinel.direction,
                    surface_distance=DESIRED_OBJECT_DISTANCE,
                )
            ),
        )

    @given(
        slide_distance=slide_distances,
        object_coverage=st.floats(
            min_value=MIN_OBJECT_COVERAGE,
            max_value=EDGE_OBJECT_COVERAGE,
            exclude_max=True,
        ),
    )
    @patch(
        "tbp.monty.frameworks.models.motor_policies.SurfacePolicy.tangential_direction"
    )
    def test_returns_slide_shortened_by_object_coverage_given_object_at_edge(
        self,
        tangential_direction_mock: Mock,
        slide_distance: float,
        object_coverage: float,
    ) -> None:
        policy = SurfacePolicy(
            alpha=0.1,
            desired_object_distance=DESIRED_OBJECT_DISTANCE,
            slide_distance=slide_distance,
            action_sampler=Mock(),
            agent_id=AGENT_ID,
        )
        percept = Mock()
        percept.get_feature_by_name.return_value = object_coverage
        tangential_direction_mock.return_value = sentinel.direction

        action = policy._slide_along_surface(Mock(), Mock(), percept)

        self.assertEqual(
            dict(action),
            dict(
                SlideAlongSurface(
                    agent_id=AGENT_ID,
                    distance=slide_distance / (4 / object_coverage),
                    direction=sentinel.direction,
                    surface_distance=DESIRED_OBJECT_DISTANCE,
                )
            ),
        )


class SurfacePolicyCurvatureInformedTest(unittest.TestCase):
    def setUp(self) -> None:
        self.agent_id = AGENT_ID
        self.policy = SurfacePolicyCurvatureInformed(
            alpha=0.1,
            pc_alpha=0.5,
            max_pc_bias_steps=32,
            min_general_steps=8,
            min_heading_steps=12,
            action_sampler=UniformlyDistributedSampler(actions=[LookUp]),
            agent_id=self.agent_id,
            desired_object_distance=0.025,
        )
        self.location = np.array([1.0, 2.0, 3.0])
        self.tangent_norm = np.array([0, 1, 0])
        self.percept = Message(
            location=self.location,
            morphological_features={
                "pose_vectors": SurfacePoseVectors(
                    np.array([self.tangent_norm.tolist(), [1, 0, 0], [0, 0, -1]])
                ),
                "pose_fully_defined": True,
                "on_object": 1,
            },
            non_morphological_features={
                "principal_curvatures_log": [0, 0.5],
                "hsv": [0, 1, 1],
            },
            confidence=1.0,
            pass_message=True,
            process_features_in_lm=True,
            sender_id="patch",
            sender_type="SM",
        )

    def test_appends_to_tangent_locs_and_tangent_norms_if_last_action_is_slide_along_surface(  # noqa: E501
        self,
    ):
        self.policy.last_surface_policy_action = SlideAlongSurface(
            agent_id=self.agent_id,
            distance=0.004,
            direction=(0.0, 1.0, 0.0),
            surface_distance=0.025,
        )

        with patch("tbp.monty.frameworks.models.motor_policies.SurfacePolicy.__call__"):
            self.policy(
                RuntimeContext(rng=np.random.RandomState(42)),
                Observations(),
                MotorSystemState(),
                self.percept,
                None,
            )

        self.assertEqual(len(self.policy.tangent_locs), 1)
        np.testing.assert_array_equal(self.policy.tangent_locs[0], self.location)
        self.assertEqual(len(self.policy.tangent_norms), 1)
        np.testing.assert_array_equal(self.policy.tangent_norms[0], self.tangent_norm)

    def test_appends_none_to_tangent_norms_if_last_action_is_move_to_surface_but_no_pose_vectors_in_state(  # noqa: E501
        self,
    ):
        del self.percept.morphological_features["pose_vectors"]
        self.policy.last_surface_policy_action = MoveToSurface(
            agent_id=self.agent_id, surface_distance=0.025
        )

        with patch("tbp.monty.frameworks.models.motor_policies.SurfacePolicy.__call__"):
            self.policy(
                RuntimeContext(rng=np.random.RandomState(42)),
                Observations(),
                MotorSystemState(),
                self.percept,
                None,
            )

        self.assertEqual(len(self.policy.tangent_locs), 1)
        np.testing.assert_array_equal(self.policy.tangent_locs[0], self.location)
        self.assertEqual(self.policy.tangent_norms, [None])

    def test_does_not_append_to_tangent_locs_and_tangent_norms_if_last_action_did_not_put_sensor_on_surface(  # noqa: E501
        self,
    ):
        self.policy.last_surface_policy_action = LookUp(
            agent_id=self.agent_id, rotation_degrees=0
        )

        with patch("tbp.monty.frameworks.models.motor_policies.SurfacePolicy.__call__"):
            self.policy(
                RuntimeContext(rng=np.random.RandomState(42)),
                Observations(),
                MotorSystemState(),
                self.percept,
                None,
            )

        self.assertEqual(self.policy.tangent_locs, [])
        self.assertEqual(self.policy.tangent_norms, [])


class PredefinedPolicyReadActionFileTest(unittest.TestCase):
    def setUp(self) -> None:
        self.agent_id = AGENT_ID
        self.actions_file = Path(__file__).parent / "motor_policies_test_actions.jsonl"

    def test_read_action_file(self) -> None:
        # For this test, we write our own actions to a temporary file instead of
        # loading a file on disk. It's a better guarantee that we're loading the
        # actions exactly as expected.
        expected = [
            TurnRight(agent_id=self.agent_id, rotation_degrees=5.0),
            LookDown(
                agent_id=self.agent_id,
                rotation_degrees=10.0,
                constraint_degrees=90.0,
            ),
            TurnLeft(agent_id=self.agent_id, rotation_degrees=10.0),
            LookUp(
                agent_id=self.agent_id,
                rotation_degrees=10.0,
                constraint_degrees=90.0,
            ),
            TurnRight(agent_id=self.agent_id, rotation_degrees=5.0),
        ]
        with tempfile.TemporaryDirectory() as data_path:
            actions_file = Path(data_path) / "actions.jsonl"
            actions_file.write_text(
                "\n".join(json.dumps(a, cls=ActionJSONEncoder) for a in expected) + "\n"
            )
            loaded = PredefinedPolicy.read_action_file(actions_file)
            self.assertEqual(len(loaded), len(expected))
            for loaded_action, expected_action in zip(loaded, expected, strict=True):
                self.assertEqual(dict(loaded_action), dict(expected_action))

    def test_cycles_continuously(self) -> None:
        policy = PredefinedPolicy(
            agent_id=self.agent_id,
            file_name=self.actions_file,
        )
        cycle_length = len(policy.action_list)
        ctx = RuntimeContext(rng=np.random.RandomState(42))
        observations = Observations()
        returned_actions: list[Action] = []
        for _ in range(2 * cycle_length):
            result = policy(ctx, observations, MotorSystemState(), FakeMessage(), None)
            assert len(result.actions) == 1, "Expected one action"
            returned_actions.append(result.actions[0])

        for i in range(cycle_length):
            first_occurrence = returned_actions[i]
            second_occurrence = returned_actions[i + cycle_length]
            self.assertEqual(first_occurrence, second_occurrence)


class JumpToGoalTest(ParametrizedTestCase):
    def setUp(self) -> None:
        self.agent_id = AGENT_ID
        self.policy = JumpToGoal(
            self.agent_id, SensorID("view_finder"), desired_object_distance=0.03
        )
        self.motor_system_state = MotorSystemState(
            {
                self.agent_id: AgentState(
                    sensors={
                        SensorID("sensor_id_0"): SensorState(
                            position=cast("VectorXYZ", (0, 0, 0)), rotation=qt.one
                        )
                    },
                    position=cast("VectorXYZ", (0, 0, 0)),
                    rotation=qt.one,
                )
            }
        )

    @given(
        goal_location=vectors_3d(min_value=-1, max_value=1, dtype=np.float64),
        goal_normal=nonzero_magnitude_vectors(
            min_value=-1, max_value=1, dtype=np.float64
        ),
        desired_object_distance=st.floats(min_value=0.01, max_value=1.0),
    )
    def test_generates_actions_that_align_forward_axis_with_inverse_of_goal_normal(
        self,
        goal_location: np.ndarray,
        goal_normal: np.ndarray,
        desired_object_distance: float,
    ) -> None:
        policy = JumpToGoal(
            agent_id=AGENT_ID,
            sensor_id=SensorID("view_finder"),
            desired_object_distance=desired_object_distance,
        )
        goal_normal = normalize(goal_normal)
        goal = Goal(
            location=goal_location,
            morphological_features={
                "pose_vectors": SurfaceNormal(goal_normal),
                "pose_fully_defined": True,
            },
            non_morphological_features=None,
            confidence=1.0,
            pass_message=True,
            sender_id="test",
            sender_type="SM",
            process_features_in_lm=True,
            goal_tolerances=None,
            info=None,
        )

        policy_result = policy(
            ctx=Mock(),
            observations=Mock(),
            state=self.motor_system_state,
            percept=Mock(),
            goal=goal,
        )
        assert isinstance(policy_result, MotorPolicyResult)

        self.assertEqual(len(policy_result.actions), 2)
        set_agent_pose = policy_result.actions[0]
        assert isinstance(set_agent_pose, SetAgentPose)
        set_sensor_rotation = policy_result.actions[1]
        assert isinstance(set_sensor_rotation, SetSensorRotation)

        match goal.morphological_features["pose_vectors"]:
            case SurfacePoseVectors(surface_normal=surface_normal):
                goal_surface_normal = surface_normal
            case SurfaceNormal(value):
                goal_surface_normal = value
            case _:
                raise TypeError(
                    "Goal pose vectors must be one of SurfacePoseVectors or "
                    "SurfaceNormal"
                )

        target_agent_location = (
            goal_location
            + DISPLACEMENT_SCALING * desired_object_distance * goal_surface_normal
        )

        np.testing.assert_allclose(
            set_agent_pose.location, target_agent_location, atol=DEFAULT_TOLERANCE
        )
        rotation = Rotation.from_quat(
            [
                # TODO(tslominski-tbp): Needs update when we use QuaternionWXYZ like
                # we're supposed to.
                set_agent_pose.rotation_quat.w,  # type: ignore[attr-defined]
                set_agent_pose.rotation_quat.x,  # type: ignore[attr-defined]
                set_agent_pose.rotation_quat.y,  # type: ignore[attr-defined]
                set_agent_pose.rotation_quat.z,  # type: ignore[attr-defined]
            ]
        )
        new_forward_axis = rotation.as_matrix()[:, 2]
        np.testing.assert_allclose(
            new_forward_axis,
            goal_surface_normal,
            atol=DEFAULT_TOLERANCE,
        )

        # Sensor rotation must be identity.
        np.testing.assert_allclose(
            qt.as_float_array(set_sensor_rotation.rotation_quat),
            qt.as_float_array(qt.one),
            atol=DEFAULT_TOLERANCE,
        )

    @parametrize("has_post_jump_goal", [(True,), (False,)])
    @given(
        agent_position=vectors_3d(min_value=-1, max_value=1, dtype=np.float64),
        agent_rotation=quaternions(),
        sensor_rotation=quaternions(),
    )
    def test_returns_undo_actions_status_ready_if_undo_is_needed_regardless_of_new_goal(
        self,
        has_post_jump_goal: bool,
        agent_position: npt.NDArray[np.float64],
        agent_rotation: qt.quaternion,
        sensor_rotation: qt.quaternion,
    ) -> None:
        pre_jump_state = MotorSystemState(
            {
                self.agent_id: AgentState(
                    position=cast("VectorXYZ", tuple(agent_position)),
                    rotation=agent_rotation,
                    sensors={
                        SensorID("sensor_id_0"): SensorState(
                            position=cast("VectorXYZ", (0, 0, 0)),
                            rotation=sensor_rotation,
                        ),
                    },
                ),
            },
        )
        goal = Mock(
            location=np.zeros(3),
            morphological_features={
                "pose_vectors": DEFAULT_SURFACE_NORMAL,
            },
        )
        policy = JumpToGoal(
            self.agent_id, SensorID("view_finder"), desired_object_distance=0.03
        )
        policy(
            ctx=Mock(),
            observations=Mock(),
            state=pre_jump_state,
            percept=Mock(),
            goal=goal,
        )

        post_jump_goal = (
            Mock(
                location=np.zeros(3),
                morphological_features={
                    "pose_vectors": DEFAULT_SURFACE_NORMAL,
                },
            )
            if has_post_jump_goal
            else None
        )

        post_jump_percept = Mock(get_on_object=Mock(return_value=False))
        policy_result = policy(
            ctx=Mock(),
            observations=Mock(),
            state=self.motor_system_state,
            percept=post_jump_percept,
            goal=post_jump_goal,
        )

        assert isinstance(policy_result, MotorPolicyResult)
        self.assertEqual(policy_result.status, PolicyStatus.READY)
        self.assertEqual(len(policy_result.actions), 2)
        set_agent_pose = policy_result.actions[0]
        assert isinstance(set_agent_pose, SetAgentPose)
        set_sensor_rotation = policy_result.actions[1]
        assert isinstance(set_sensor_rotation, SetSensorRotation)

        agent_state = pre_jump_state[self.agent_id]
        np.testing.assert_array_equal(set_agent_pose.location, agent_state.position)
        np.testing.assert_array_equal(
            qt.as_float_array(set_agent_pose.rotation_quat),
            qt.as_float_array(agent_state.rotation),
        )
        sensor_state = agent_state.sensors[SensorID("sensor_id_0")]
        np.testing.assert_array_equal(
            qt.as_float_array(set_sensor_rotation.rotation_quat),
            qt.as_float_array(sensor_state.rotation),
        )

        post_jump_percept.get_on_object.assert_called_once_with()

    @given(
        goal_location=vectors_3d(min_value=-1, max_value=1, dtype=np.float64),
        goal_normal=nonzero_magnitude_vectors(
            min_value=-1, max_value=1, dtype=np.float64
        ),
        desired_object_distance=st.floats(min_value=0.01, max_value=1.0),
    )
    def test_returns_new_jump_actions_status_in_progress_if_undo_is_not_needed_after_jump_and_goal_is_provided(  # noqa: E501
        self,
        goal_location: np.ndarray,
        goal_normal: np.ndarray,
        desired_object_distance: float,
    ) -> None:
        policy = JumpToGoal(
            agent_id=AGENT_ID,
            sensor_id=SensorID("view_finder"),
            desired_object_distance=desired_object_distance,
        )
        first_goal = Mock(
            location=np.zeros(3),
            morphological_features={
                "pose_vectors": DEFAULT_SURFACE_NORMAL,
            },
        )
        goal_normal = normalize(goal_normal)
        second_goal = Mock(
            location=goal_location,
            morphological_features={
                "pose_vectors": SurfaceNormal(goal_normal),
            },
        )

        policy(
            ctx=Mock(),
            observations=Mock(),
            state=self.motor_system_state,
            percept=Mock(),
            goal=first_goal,
        )
        post_jump_percept = Mock(get_on_object=Mock(return_value=True))
        policy_result = policy(
            ctx=Mock(),
            observations=Mock(),
            state=self.motor_system_state,
            percept=post_jump_percept,
            goal=second_goal,
        )
        assert isinstance(policy_result, MotorPolicyResult)
        self.assertEqual(policy_result.status, PolicyStatus.IN_PROGRESS)

        self.assertEqual(len(policy_result.actions), 2)
        set_agent_pose = policy_result.actions[0]
        assert isinstance(set_agent_pose, SetAgentPose)
        set_sensor_rotation = policy_result.actions[1]
        assert isinstance(set_sensor_rotation, SetSensorRotation)

        match second_goal.morphological_features["pose_vectors"]:
            case SurfacePoseVectors(surface_normal=surface_normal):
                second_goal_surface_normal = surface_normal
            case SurfaceNormal(value):
                second_goal_surface_normal = value
            case _:
                raise TypeError(
                    "Goal pose vectors must be one of SurfacePoseVectors or "
                    "SurfaceNormal"
                )

        target_agent_location = (
            goal_location
            + DISPLACEMENT_SCALING
            * desired_object_distance
            * second_goal_surface_normal
        )

        np.testing.assert_allclose(
            set_agent_pose.location, target_agent_location, atol=DEFAULT_TOLERANCE
        )
        rotation = Rotation.from_quat(
            [
                # TODO(tslominski-tbp): Needs update when we use QuaternionWXYZ like
                # we're supposed to.
                set_agent_pose.rotation_quat.w,  # type: ignore[attr-defined]
                set_agent_pose.rotation_quat.x,  # type: ignore[attr-defined]
                set_agent_pose.rotation_quat.y,  # type: ignore[attr-defined]
                set_agent_pose.rotation_quat.z,  # type: ignore[attr-defined]
            ]
        )
        new_forward_axis = rotation.as_matrix()[:, 2]
        np.testing.assert_allclose(
            new_forward_axis,
            second_goal_surface_normal,
            atol=DEFAULT_TOLERANCE,
        )

        # Sensor rotation must be identity.
        np.testing.assert_allclose(
            qt.as_float_array(set_sensor_rotation.rotation_quat),
            qt.as_float_array(qt.one),
            atol=DEFAULT_TOLERANCE,
        )

        post_jump_percept.get_on_object.assert_called_once_with()

    def test_returns_no_actions_status_ready_if_undo_is_not_needed_after_jump_and_goal_is_none(  # noqa: E501
        self,
    ) -> None:
        goal = Mock(
            location=np.zeros(3),
            morphological_features={
                "pose_vectors": DEFAULT_SURFACE_NORMAL,
            },
        )

        policy = JumpToGoal(
            self.agent_id, SensorID("view_finder"), desired_object_distance=0.03
        )
        policy(
            ctx=Mock(),
            observations=Mock(),
            state=self.motor_system_state,
            percept=Mock(),
            goal=goal,
        )
        post_jump_percept = Mock(get_on_object=Mock(return_value=True))

        policy_result = policy(
            ctx=Mock(suppress_runtime_errors=False),
            observations=Mock(),
            state=self.motor_system_state,
            percept=post_jump_percept,
            goal=None,
        )
        assert isinstance(policy_result, MotorPolicyResult)
        self.assertEqual(policy_result.status, PolicyStatus.READY)
        self.assertEqual(len(policy_result.actions), 0)

        post_jump_percept.get_on_object.assert_called_once_with()


class InformedPolicyRandomWalkTest(unittest.TestCase):
    def setUp(self) -> None:
        self.agent_id = AGENT_ID

    def test_returns_no_actions_status_ready_if_never_on_object(self) -> None:
        policy = InformedPolicyRandomWalk(self.agent_id, Mock())
        percept = Mock()
        percept.get_on_object.return_value = False
        result = policy(
            ctx=Mock(),
            observations=Mock(),
            state=MotorSystemState(),
            percept=percept,
            goal=Mock(),
        )
        assert isinstance(result, MotorPolicyResult)
        self.assertEqual(result.actions, [])
        self.assertIs(result.status, PolicyStatus.READY)

        percept.get_on_object.assert_called_with()

        for _ in range(10):
            result = policy(
                ctx=Mock(),
                observations=Mock(),
                state=MotorSystemState(),
                percept=percept,
                goal=Mock(),
            )
            assert isinstance(result, MotorPolicyResult)
            self.assertEqual(result.actions, [])
            self.assertIs(result.status, PolicyStatus.READY)
            percept.get_on_object.assert_called_with()

    def test_returns_sampled_action_status_ready_when_on_object(self) -> None:
        action_sampler_mock = Mock()
        action = LookUp(agent_id=self.agent_id, rotation_degrees=90)
        action_sampler_mock.sample.return_value = action
        policy = InformedPolicyRandomWalk(self.agent_id, action_sampler_mock)
        percept = Mock()
        percept.get_on_object.return_value = True
        rng_mock = Mock()

        result = policy(
            ctx=Mock(rng=rng_mock),
            observations=Mock(),
            state=MotorSystemState(),
            percept=percept,
            goal=Mock(),
        )

        percept.get_on_object.assert_called_once_with()
        action_sampler_mock.sample.assert_called_once_with(self.agent_id, rng_mock)
        assert isinstance(result, MotorPolicyResult)
        self.assertEqual(result.actions, [action])
        self.assertIs(result.status, PolicyStatus.READY)

    @patch("tbp.monty.frameworks.models.motor_policies.fixme_undo_last_action")
    def test_returns_undo_status_ready_when_off_object_after_on_object(
        self,
        fixme_undo_last_action_mock: Mock,
    ) -> None:
        action_sampler_mock = Mock()
        action_mock = Mock()
        undo_action_mock = Mock()
        fixme_undo_last_action_mock.return_value = undo_action_mock
        action_sampler_mock.sample.return_value = action_mock
        policy = InformedPolicyRandomWalk(self.agent_id, action_sampler_mock)
        percept = Mock()
        percept.get_on_object.return_value = True
        rng_mock = Mock()

        policy(
            ctx=Mock(rng=rng_mock),
            observations=Mock(),
            state=MotorSystemState(),
            percept=percept,
            goal=Mock(),
        )

        fixme_undo_last_action_mock.assert_called_once_with(action_mock)

        percept.get_on_object.return_value = False
        result = policy(
            ctx=Mock(rng=rng_mock),
            observations=Mock(),
            state=MotorSystemState(),
            percept=percept,
            goal=Mock(),
        )

        percept.get_on_object.assert_called_with()

        assert isinstance(result, MotorPolicyResult)
        self.assertEqual(result.actions, [undo_action_mock])
        self.assertIs(result.status, PolicyStatus.READY)

    @patch("tbp.monty.frameworks.models.motor_policies.fixme_undo_last_action")
    def test_returns_undo_of_undo_status_ready_when_off_object_after_off_object_after_on_object(  # noqa: E501
        self,
        fixme_undo_last_action_mock: Mock,
    ) -> None:
        action_sampler_mock = Mock()
        action_mock = Mock()
        undo_action_mock = Mock()
        undo_of_undo_action_mock = Mock()
        fixme_undo_last_action_mock.return_value = undo_action_mock
        action_sampler_mock.sample.return_value = action_mock
        policy = InformedPolicyRandomWalk(self.agent_id, action_sampler_mock)
        percept = Mock()
        percept.get_on_object.return_value = True
        rng_mock = Mock()

        policy(
            ctx=Mock(rng=rng_mock),
            observations=Mock(),
            state=MotorSystemState(),
            percept=percept,
            goal=Mock(),
        )

        fixme_undo_last_action_mock.assert_called_once_with(action_mock)

        fixme_undo_last_action_mock.return_value = undo_of_undo_action_mock
        percept.get_on_object.return_value = False
        policy(
            ctx=Mock(rng=rng_mock),
            observations=Mock(),
            state=MotorSystemState(),
            percept=percept,
            goal=Mock(),
        )

        fixme_undo_last_action_mock.assert_called_with(undo_action_mock)
        percept.get_on_object.assert_called_with()

        result = policy(
            ctx=Mock(rng=rng_mock),
            observations=Mock(),
            state=MotorSystemState(),
            percept=percept,
            goal=Mock(),
        )

        fixme_undo_last_action_mock.assert_called_with(undo_of_undo_action_mock)
        assert isinstance(result, MotorPolicyResult)
        self.assertEqual(result.actions, [undo_of_undo_action_mock])
        self.assertIs(result.status, PolicyStatus.READY)
