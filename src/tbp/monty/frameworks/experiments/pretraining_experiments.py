# Copyright 2025-2026 Thousand Brains Project
# Copyright 2023-2024 Numenta Inc.
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

import logging
from pathlib import Path

import numpy as np
from omegaconf import DictConfig, OmegaConf

from tbp.monty.frameworks.environments.positioning_procedures import ObjectNotVisible
from tbp.monty.frameworks.experiments.mode import ExperimentMode
from tbp.monty.frameworks.experiments.monty_experiment import (
    MontyExperiment,
    PreEpisodeResult,
)
from tbp.monty.geometry import Rotation

__all__ = ["MontySupervisedObjectPretrainingExperiment"]

logger = logging.getLogger(__name__)


class MontySupervisedObjectPretrainingExperiment(MontyExperiment):
    """Just run exploratory steps and tell the model the object and pose.

    This is used to pretrain models of objects such that we don't always have to start
    learning from scratch. Since we provide the model with the object label and pose we
    do not have to perform matching steps. We just run exploratory steps and use the
    collected observations to update the models in memory.

    NOTE: This is not really an experiment, it is more a pretraining step to generate
    models that can then be loaded at the beginning of an experiment.
    """

    def __init__(self, config: DictConfig):
        # If we just add "pretrained" to dir at save time, then logs are stored in one
        # place and models in another. Changing the config ensures every reference to
        # output_dir has "pretrained" added to it
        config = OmegaConf.to_object(config)
        output_dir = Path(config["logging"]["output_dir"])
        config["logging"]["output_dir"] = output_dir / "pretrained"
        self.first_epoch_object_location = {}
        self.skip_on_object_not_visible = config.get(
            "skip_on_object_not_visible", False
        )
        super().__init__(config)

    def setup_experiment(self, config):
        super().setup_experiment(config)
        if "agents" in config["environment"]["env_init_args"]:
            agents_config = config["environment"]["env_init_args"]["agents"]
            # Introspect the first agent partial to determine what the
            # original sensor positions were.
            # TODO: Support more than one agent, this assumes there's only one.
            sensor_cfgs = agents_config[0].keywords["sensor_configs"]
            self.sensor_pos = np.array(
                [sensor["position"] for sensor in sensor_cfgs.values()]
            )
        else:
            self.sensor_pos = np.array([0, 0, 0])

    def pre_episode(self) -> PreEpisodeResult:
        try:
            result = super().pre_episode()
        except ObjectNotVisible as error:
            if (
                not self.skip_on_object_not_visible
                or self.experiment_mode is not ExperimentMode.TRAIN
            ):
                raise
            target = self.env_interface.primary_target
            logger.warning(
                "Skipping training pose: object=%s position=%s rotation=%s reason=%s",
                target.object_name,
                target.position,
                target.euler_rotation,
                error,
            )
            self.train_episodes += 1
            self.env_interface.post_episode()
            return PreEpisodeResult(proceed=False)

        self.model.fixme_set_ground_truth(self.env_interface.primary_target)

        # if it's the first time this object is shown, save its location. This is
        # needed to provide the correct offset from the learned model when supervising.
        current_object = self.env_interface.primary_target.object_name
        if current_object not in self.first_epoch_object_location:
            self.first_epoch_object_location[current_object] = (
                self.env_interface.primary_target.position
            )

        # Save compute if we are providing labels to all models, so don't need to
        # perform matching parts of LM updates (default is matching_step)
        all_lm_ids = [lm.learning_module_id for lm in self.model.learning_modules]
        if set(self.supervised_lm_ids) == set(all_lm_ids):
            self.model.switch_to_exploratory_step()

        return result

    def post_episode(self) -> None:
        self._pass_target_info_to_model()
        return super().post_episode()

    def _pass_target_info_to_model(self) -> None:
        # Pass target info to model --> will overwrite (where specified)
        # with the ground truth labels just before models are updated in memory.
        target = self.env_interface.primary_target
        self.model.detected_object = self.model.primary_target.object_name
        for lm in self.model.learning_modules:
            if lm.learning_module_id in self.supervised_lm_ids:
                lm.detected_object = target.object_name
                lm.buffer.stats["possible_matches"] = [target.object_name]
                lm.buffer.stats["detected_location_on_model"] = np.array(
                    self.first_epoch_object_location[target.object_name]
                )
                lm.buffer.stats["detected_location_rel_body"] = np.array(
                    target.position
                )
                lm.buffer.stats["detected_rotation"] = target.euler_rotation
                lm.detected_rotation_r = Rotation.from_quat(target.quat_rotation).inv()
                lm.buffer.stats["detected_scale"] = target.scale
            else:
                # wipe LMs hypotheses so we don't update those models
                lm.possible_matches = []
                lm.detected_object = None
                lm.detected_pose = None
                lm.detected_rotation_r = None
                lm.buffer.stats["detected_location_on_model"] = None
                lm.buffer.stats["detected_location_rel_body"] = None
                lm.buffer.stats["detected_rotation"] = None
                lm.buffer.stats["detected_scale"] = None

        if len(self.model.learning_modules) > 1:
            for i, lm in enumerate(self.model.learning_modules):
                if i == 0:
                    first_pos = self.sensor_pos[0]
                else:
                    lm_offset = self.sensor_pos[i] - first_pos
                    if lm.detected_object:
                        lm.buffer.stats["detected_location_rel_body"] += lm_offset
                        # Rotate offset into model RF
                        lm_offset_model_rf = lm.detected_rotation_r.apply(lm_offset)
                        lm.buffer.stats["detected_location_on_model"] += (
                            lm_offset_model_rf
                        )

    def post_epoch(self):
        """Post epoch without saving state_dict."""
        self.logger_handler.post_epoch(self.logger_args)

        self.train_epochs += 1
        self.train_env_interface.post_epoch()

    def train(self):
        """Save state_dict at the end of training."""
        self.experiment_mode = ExperimentMode.TRAIN
        self.logger_handler.pre_train(self.logger_args)
        self.model.set_experiment_mode(self.experiment_mode)
        for _ in range(self.n_train_epochs):
            self.run_epoch()
        self.logger_handler.post_train(self.logger_args)
        # Save only at the end of pretraining
        self.save_state_dir(output_dir=self.output_dir)

    def evaluate(self):
        """Use experiment just for supervised pretraining -> no eval."""
        logger.warning("No evaluation mode for supervised experiment.")
        pass
