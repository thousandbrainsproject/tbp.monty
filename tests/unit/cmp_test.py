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
import unittest
from typing import Literal, TypedDict

import numpy as np
import numpy.typing as npt
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from tbp.monty.cmp import AttentionRegion, Goal, Message, encode_goal, location_mean
from tbp.monty.frameworks.models.buffer import BufferEncoder
from tbp.monty.geometry import Rotation, SurfaceNormal
from tests.strategies.arrays import (
    float64_array,
    float_array_n_by_3,
    float_array_not_1d,
    float_array_not_n_by_3,
)
from tests.strategies.cmp import attention_regions, message, messages


class LocationMeanTest(unittest.TestCase):
    @given(messages=messages(location_strategy=float64_array((3,)), min_messages=1))
    def test_returns_mean_of_locations(self, messages: list[Message]) -> None:
        expected_mean = np.mean(
            [m.location for m in messages if m.location is not None], axis=0
        )
        actual_mean = location_mean(messages)
        np.testing.assert_array_equal(expected_mean, actual_mean)

    @given(
        messages=messages(location_strategy=float64_array((3,))),
        none_message=message(location_strategy=st.just(None)),
        data=st.data(),
    )
    def test_filters_out_none_locations(
        self, messages: list[Message], none_message: Message, data: st.DataObject
    ) -> None:
        mean = location_mean(messages)

        # inclusive of len(messages) to allow insertion at the end
        index = data.draw(st.integers(0, len(messages)), label="index")
        messages.insert(index, none_message)

        mean_with_none = location_mean(messages)

        np.testing.assert_array_equal(mean, mean_with_none)

    @given(none_message=message(location_strategy=st.just(None)))
    def test_returns_none_when_no_valid_locations(self, none_message: Message) -> None:
        self.assertIsNone(location_mean([none_message]))
        self.assertIsNone(location_mean([]))


class MessageIsFromSMTest(unittest.TestCase):
    @given(
        from_sm=message(sender_strategy=st.just(("sensor_module", "SM"))),
    )
    def test_returns_true_for_message_from_sensor_module(
        self, from_sm: Message
    ) -> None:
        self.assertTrue(from_sm.is_from_sm())

    @given(
        from_lm=message(sender_strategy=st.just(("learning_module", "LM"))),
    )
    def test_returns_false_for_message_not_from_sensor_module(
        self, from_lm: Message
    ) -> None:
        self.assertFalse(from_lm.is_from_sm())


class _MessageArgs(TypedDict):
    location: npt.NDArray[np.float64] | None
    morphological_features: dict[str, object]
    non_morphological_features: dict[str, object]
    confidence: float
    pass_message: bool
    sender_id: str
    sender_type: Literal["SM", "LM"]
    process_features_in_lm: bool


class CMPAttributeValidationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.message_args: _MessageArgs = {
            "location": None,
            "morphological_features": {
                "pose_vectors": SurfaceNormal(np.array([1.0, 0.0, 0.0])),
                "pose_fully_defined": True,
            },
            "non_morphological_features": {},
            "confidence": 1.0,
            "pass_message": True,
            "sender_id": "SM_0",
            "sender_type": "SM",
            "process_features_in_lm": True,
        }

    def test_message_missing_pose_vectors_raises_assertion_error(self) -> None:
        del self.message_args["morphological_features"]["pose_vectors"]

        with self.assertRaises(AssertionError) as raised:
            Message(**self.message_args)

        self.assertEqual(
            str(raised.exception),
            "pose_vectors should be in morphological_features but keys are "
            "dict_keys(['pose_fully_defined'])",
        )

    def test_message_invalid_pose_vectors_raises_assertion_error(self) -> None:
        self.message_args["morphological_features"]["pose_vectors"] = np.eye(2)

        with self.assertRaises(AssertionError) as raised:
            Message(**self.message_args)

        self.assertEqual(
            str(raised.exception),
            "pose_vectors must be an instance of SurfacePoseVectors, SurfaceNormal, "
            "or OrientationMatrix but type is "
            f"{type(self.message_args['morphological_features']['pose_vectors'])}",
        )

    def test_message_invalid_pose_fully_defined_raises_assertion_error(self) -> None:
        self.message_args["morphological_features"]["pose_fully_defined"] = 1

        with self.assertRaises(AssertionError) as raised:
            Message(**self.message_args)

        self.assertEqual(
            str(raised.exception),
            "pose_fully_defined must be a boolean but type is <class 'int'>",
        )

    def test_goal_missing_pose_vectors_raises_assertion_error(self) -> None:
        del self.message_args["morphological_features"]["pose_vectors"]

        with self.assertRaises(AssertionError) as raised:
            Goal(goal_tolerances=None, **self.message_args)

        self.assertEqual(
            str(raised.exception),
            "pose_vectors should be in morphological_features but keys are "
            "dict_keys(['pose_fully_defined'])",
        )

    def test_goal_invalid_pose_fully_defined_raises_assertion_error(self) -> None:
        self.message_args["morphological_features"]["pose_fully_defined"] = 1

        with self.assertRaises(AssertionError) as raised:
            Goal(goal_tolerances=None, **self.message_args)

        self.assertEqual(
            str(raised.exception),
            "pose_fully_defined must be a boolean or None but type is <class 'int'>",
        )


class EncodeGoalTest(unittest.TestCase):
    def setUp(self):
        self.goal_dict = {
            "location": np.array([0, 1.5, 0]),
            "morphological_features": {
                "pose_vectors": SurfaceNormal(np.array([1.0, 0.0, 0.0])),
                "pose_fully_defined": None,
                "on_object": 1,
            },
            "non_morphological_features": None,
            "confidence": 1.0,
            "pass_message": True,
            "process_features_in_lm": True,
            "sender_id": "LM_0",
            "sender_type": "GSG",
            "goal_tolerances": None,
            "info": {
                "hypothesis_to_test": {
                    "graph_id": "mug",
                    "location": np.array([0, 1.5, 0]),
                    "rotation": Rotation.from_matrix(np.eye(3)),
                    "scale": 1.0,
                    "evidence": 1.0,
                },
                "achieved": False,
                "matching_step_when_output_goal_set": None,
            },
        }
        self.goal = Goal(**self.goal_dict)

    def test_encode(self):
        dct = encode_goal(self.goal)
        self.assertDictEqual(dct, self.goal_dict)

    def test_json_serialization(self):
        self.assertDictEqual(
            json.loads(json.dumps(self.goal, cls=BufferEncoder)),
            json.loads(json.dumps(self.goal_dict, cls=BufferEncoder)),
        )


@st.composite
def mismatched_locations_and_weights(
    draw: st.DrawFn,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Returns a tuple of locations and weights with mismatched first dimensions."""
    locations = draw(float_array_n_by_3())
    loc_length = len(locations)
    if loc_length == 0:
        weight_length = st.integers(min_value=1, max_value=10)
    else:
        weight_length = st.one_of(
            st.integers(min_value=0, max_value=loc_length - 1),
            st.integers(min_value=loc_length + 1, max_value=loc_length + 10),
        )

    weights = draw(
        arrays(
            dtype=np.float64,
            shape=st.tuples(weight_length),
            elements=st.just(0.0),
            fill=st.just(0.0),
        )
    )
    return locations, weights


@st.composite
def locations_and_a_weight(
    draw: st.DrawFn,
) -> tuple[npt.NDArray[np.float64], float]:
    """Returns a tuple of locations and weights with matching first dimensions."""
    locations = draw(float_array_n_by_3())
    weight = draw(st.floats(allow_nan=False, allow_infinity=False))
    return locations, weight


class AttentionRegionTest(unittest.TestCase):
    @given(locations=float_array_not_n_by_3())
    def test_initialized_with_locations_not_n_by_3_raises_value_error(
        self,
        locations: npt.NDArray[np.float64],
    ):
        with self.assertRaises(ValueError):
            AttentionRegion(locations=locations, weights=np.ones(locations.shape[0]))

    @given(weights=float_array_not_1d())
    def test_initialized_with_weights_not_1d_raises_value_error(
        self,
        weights: npt.NDArray[np.float64],
    ):
        with self.assertRaises(ValueError):
            AttentionRegion(locations=np.ones((weights.shape[0], 3)), weights=weights)

    @given(mismatched=mismatched_locations_and_weights())
    def test_initialized_with_mismatched_number_of_locations_and_weights_raises_value_error(  # noqa: E501
        self,
        mismatched: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    ):
        locations, weights = mismatched
        with self.assertRaises(ValueError):
            AttentionRegion(locations=locations, weights=weights)

    @given(locations_and_a_weight=locations_and_a_weight())
    def test_uniform_gives_every_location_the_weight(
        self,
        locations_and_a_weight: tuple[npt.NDArray[np.float64], float],
    ):
        locations, weight = locations_and_a_weight
        attention_region = AttentionRegion.uniform(locations=locations, weight=weight)
        np.testing.assert_array_equal(
            attention_region.weights, np.full(locations.shape[0], weight)
        )

    @settings(deadline=None)
    @given(attention_regions=attention_regions())
    def test_concat_keeps_every_location_and_weight_in_order(
        self, attention_regions: list[AttentionRegion]
    ):
        attention_region = AttentionRegion.concat(attention_regions)
        if len(attention_regions) == 0:
            self.assertEqual(len(attention_region.locations), 0)
            self.assertEqual(len(attention_region.weights), 0)
            self.assertEqual(len(attention_region), 0)
        else:
            np.testing.assert_array_equal(
                attention_region.locations,
                np.concatenate([ar.locations for ar in attention_regions]),
            )
            np.testing.assert_array_equal(
                attention_region.weights,
                np.concatenate([ar.weights for ar in attention_regions]),
            )
            self.assertEqual(
                len(attention_region), sum(len(ar) for ar in attention_regions)
            )
