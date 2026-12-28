# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from pathlib import Path

import hydra
import pytest

from tbp.monty.frameworks.models.evidence_matching.learning_module import (
    EvidenceGraphLM,
)
from tbp.monty.hydra import instantiate_experiment
from tests import HYDRA_ROOT

pytest.importorskip(
    "mujoco",
    reason="MuJoCo optional dependency not installed.",
)


def test_known_object_is_recognized_and_its_graph_extended(tmp_path: Path) -> None:
    """A known object is matched after the minimum matching steps, then learned from.

    Runs the unsupervised benchmark with its own termination conditions, but shows one
    object twice in the same rotation. The first episode creates a graph. The second
    must recognize the object and extend that graph.

    The benchmark only checks for a match after 100 matching steps. If another
    termination condition starts exploration by then, no object is ever recognized.
    """
    sampler = "experiment.config.train_env_interface_args.object_init_sampler"
    strategies = "experiment.config.recognition_strategy.strategies"
    with hydra.initialize_config_dir(version_base=None, config_dir=str(HYDRA_ROOT)):
        config = hydra.compose(
            config_name="experiment",
            overrides=[
                "experiment=surf_agent_unsupervised_10distinctobj",
                f"experiment.config.logging.output_dir={tmp_path}",
                "experiment.config.n_train_epochs=1",
                "experiment.config.train_env_interface_args.object_names=[banana]",
                f"{sampler}._target_=tbp.monty.frameworks.environments.object_init_samplers.Predefined",
                f"+{sampler}.rotations=[[0, 0, 0]]",
                # Most of the runtime is rendering, so explore less than the benchmark.
                f"{strategies}.0.num_exploratory_steps=200",
            ],
        )

    experiment = instantiate_experiment(config.experiment)
    with experiment:
        lm = experiment.model.learning_modules[0]
        assert isinstance(lm, EvidenceGraphLM)

        experiment.train()
        assert lm.terminal_state == "no_match"
        assert lm.graph_memory.get_memory_ids() == ["new_object0"]
        nodes_before = lm.graph_memory.get_num_nodes_in_graph("new_object0")

        experiment.train()
        assert lm.terminal_state == "match"
        assert lm.detected_object == "new_object0"
        assert experiment._recognition_ctx.matching_steps > 100
        assert lm.graph_memory.get_memory_ids() == ["new_object0"]
        assert lm.graph_memory.get_num_nodes_in_graph("new_object0") > nodes_before
