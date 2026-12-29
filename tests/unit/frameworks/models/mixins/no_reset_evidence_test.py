# Copyright 2025-2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

import json
from unittest import TestCase

import numpy as np
import pytest

from tbp.monty.frameworks.models.abstract_monty_classes import LearningModule
from tbp.monty.frameworks.models.buffer import BufferEncoder
from tbp.monty.frameworks.models.evidence_matching.hypotheses import Hypotheses
from tbp.monty.frameworks.models.evidence_matching.learning_module import (
    EvidenceGraphLM,
)
from tbp.monty.frameworks.models.mixins.no_reset_evidence import (
    HypothesesUpdaterGraphTelemetry,
    TheoreticalLimitLMLoggingMixin,
)
from tbp.monty.frameworks.models.no_reset_evidence_matching import (
    NoResetEvidenceGraphLM,
)


class InheritanceTheoreticalLMLoggingMixinTest(TestCase):
    @staticmethod
    def test_mixin_used_with_compatible_learning_module_does_not_error() -> None:
        class Compatible(TheoreticalLimitLMLoggingMixin, EvidenceGraphLM):
            pass

    @staticmethod
    def test_mixin_used_with_non_compatible_learning_module_raises_error() -> None:
        with pytest.raises(TypeError):

            class NonCompatible(TheoreticalLimitLMLoggingMixin, LearningModule):
                pass


class HypothesesUpdaterGraphTelemetryTest(TestCase):
    def test_buffer_encoder_encodes_hypotheses_updater_channel_telemetry(self) -> None:
        telemetry = HypothesesUpdaterGraphTelemetry(
            hypotheses_updater={},
            evidence=np.array([0, 1]),
            rotations=np.array([0, 1]),
            locations=np.array([0, 1]),
            pose_errors=np.array([0, 1]),
        )
        encoded = json.loads(json.dumps(telemetry, cls=BufferEncoder))
        self.assertEqual(
            encoded,
            {
                "hypotheses_updater": {},
                "evidence": [0, 1],
                "rotations": [0, 1],
                "locations": [0, 1],
                "pose_errors": [0, 1],
            },
        )


class TargetWithoutHypothesesTest(TestCase):
    def setUp(self) -> None:
        self.lm = NoResetEvidenceGraphLM(
            max_match_distance=0.01, tolerances={}, feature_weights={}
        )
        self.lm.has_detailed_logger = True
        self.lm.primary_target = "bowl"
        self.lm.primary_target_rotation_quat = np.array([1.0, 0.0, 0.0, 0.0])
        self.lm._hypotheses = {
            "mug": Hypotheses(
                evidence=np.array([5.0]),
                locations=np.zeros((1, 3)),
                poses=np.eye(3)[np.newaxis],
                possible=np.array([True]),
            ),
            "bowl": Hypotheses.empty(),
        }
        self.lm.current_mlh = self.lm.mlh_for_object("mug")

    def test_collecting_stats_leaves_current_mlh_unchanged(self) -> None:
        self.lm.collect_stats_to_save()

        self.assertEqual(self.lm.current_mlh["graph_id"], "mug")

    def test_target_object_pose_error_is_negative_one(self) -> None:
        stats = self.lm.collect_stats_to_save()

        self.assertEqual(stats["target_object_pose_error"], -1)
