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

import datetime
import logging
import logging.config
import pprint
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self, cast

import hydra
import numpy as np
import numpy.typing as npt
import torch
from omegaconf import DictConfig, OmegaConf

from tbp.monty.context import RuntimeContext
from tbp.monty.experiment.environment import (
    Interface,
    OneObjectPerEpisodeInterface,
    SaccadeOnImageFromStreamInterface,
    SaccadeOnImageInterface,
)
from tbp.monty.experiment.lm_memory import (
    LMMemory,
    SupervisedDetections,
    parse_lm_memory,
)
from tbp.monty.experiment.recognition_strategy import (
    RecognitionContext,
    RecognitionStrategy,
    StepType,
)
from tbp.monty.frameworks.actions.actions import Action
from tbp.monty.frameworks.experiments.hooks import NoOpStepHook, StepHook
from tbp.monty.frameworks.experiments.logger_args import LoggerArgs
from tbp.monty.frameworks.experiments.mode import ExperimentMode
from tbp.monty.frameworks.experiments.seed import episode_seed
from tbp.monty.frameworks.loggers.exp_logger import LoggingCallbackHandler
from tbp.monty.frameworks.loggers.wandb_handlers import WandbWrapper
from tbp.monty.frameworks.models.abstract_monty_classes import Observations
from tbp.monty.frameworks.models.graph_matching import MontyForGraphMatching
from tbp.monty.frameworks.models.monty_base import MontyBase
from tbp.monty.frameworks.utils.live_plotter import LivePlotter
from tbp.monty.memento import Memento

__all__ = ["MontyExperiment"]

logger = logging.getLogger("tbp.monty")


@dataclass
class PreEpisodeResult:
    """Result of the pre-episode setup."""

    proceed: bool = True
    """Whether to proceed with the episode after pre-episode setup.

    In some cases, we may want to move on to another episode without terminating the
    experiment. When `proceed` is False, the experiment should skip the current episode
    and move on to the next one without terminating.
    """


class MontyExperiment:
    """General Monty experiment class used to run sensorimotor experiments.

    This class implements the framework for setting up an environment interface and
    Monty model, the outermost loops for training and evaluating (including run epoch
    and episode).
    """

    model: MontyBase
    env_interface: Interface | None
    show_sensor_output: bool
    live_plotter: LivePlotter

    _lm_memory: dict[str, LMMemory]
    _recreation_mode: bool
    _monty_cfg: DictConfig | None  # dehydrated Monty config
    _monty_memo: Memento
    _step_hook: StepHook
    _supervised_detections: SupervisedDetections | None
    _recognition_ctx: RecognitionContext
    _recognition_strategy: RecognitionStrategy

    def __init__(self, config: DictConfig) -> None:
        """Initialize the experiment based on the provided configuration.

        Args:
            config: config specifying variables of the experiment.
        """
        self.config = config

        # Feature flag for "recreation" episode/epoch strategy.
        self._recreation_mode = False
        logger.warning(f"_recreation_mode = {self._recreation_mode}")
        self._monty_cfg = None
        self._monty_memo = {}

        self.rng = np.random.RandomState(config["seed"])

        self.do_train = config["do_train"]
        self.do_eval = config["do_eval"]
        self.experiment_mode = ExperimentMode.TRAIN
        self.n_eval_epochs = config["n_eval_epochs"]
        self.n_train_epochs = config["n_train_epochs"]
        if config["model_name_or_path"]:
            self.model_path = Path(config["model_name_or_path"])
        else:
            self.model_path = None
        self.show_sensor_output = config["show_sensor_output"]
        learning_module_ids = config["monty_config"]["learning_modules"].keys()
        self._lm_memory = parse_lm_memory(config["lm_memory"], learning_module_ids)
        self._supervised_detections = None

        if self.show_sensor_output:
            self.live_plotter = LivePlotter()

        self.train_episodes = config.get("episode", 0)
        self.eval_episodes = config.get("episode", 0)

        self._rng_seed_history: list[int] = []

        self._step_hook = config.pop("step_hook", NoOpStepHook())
        self._recognition_strategy = config.pop("recognition_strategy")
        self._recognition_ctx = RecognitionContext()

    def reset_episode_rng(self):
        """Resets the random number generator using episode-specific seed."""
        episodes = (
            self.train_episodes
            if self.model.experiment_mode is ExperimentMode.TRAIN
            else self.eval_episodes
        )
        seed = episode_seed(self.config["seed"], self.model.experiment_mode, episodes)

        if seed in self._rng_seed_history:
            logger.warning(f"RNG seed {seed} was used in a previous episode")
        self._rng_seed_history.append(seed)

        logger.info(f"resetting RNG to seed {seed}")
        self.rng = np.random.RandomState(seed)

    def setup_experiment(self, config: dict[str, Any]) -> None:
        """Set up the basic elements of a Monty experiment and initialize counters.

        Args:
            config: config specifying variables of the experiment.
        """
        self.init_loggers(self.config["logging"], self.config.get("telemetry", {}))
        logger.info(self.config)

        self._create_monty()

        if self.model_path:
            # Load from checkpoint
            model_path = self.model_path
            # Can be full file name or just the directory containing
            # the "model.pt" file saved from a previous run.
            if "model.pt" not in model_path.parts:
                model_path = model_path / "model.pt"
            state_dict = torch.load(model_path, weights_only=False)
            self.model.load_state_dict(state_dict)

        if LMMemory.SUPERVISED in self._lm_memory.values():
            self._supervised_detections = SupervisedDetections(
                self._sensor_positions(config)
            )

        self.load_environment_interfaces(config)
        self.init_monty_data_loggers(self.config["logging"])
        self.init_counters()

    def _sensor_positions(self, config: dict[str, Any]) -> npt.NDArray[np.float64]:
        if "agents" in config["environment"]["env_init_args"]:
            agents_config = config["environment"]["env_init_args"]["agents"]
            # Introspect the first agent partial to determine what the
            # original sensor positions were.
            # TODO: Support more than one agent, this assumes there's only one.
            sensor_cfgs = agents_config[0].keywords["sensor_configs"]
            return np.array([sensor["position"] for sensor in sensor_cfgs.values()])
        return np.array([0, 0, 0])

    def init_env(self, env_init_func, env_init_args):
        self.env = env_init_func(**env_init_args)

    def load_environment_interfaces(self, config):
        # Initialize everything needed for environment interface
        environment = config["environment"]
        self.init_env(environment["env_init_func"], environment["env_init_args"])

        # Initialize train environment interface if needed
        if config["do_train"]:
            env_interface_class = config["train_env_interface_class"]
            env_interface_args = dict(
                env=self.env,
                transform=environment["transform"],
                experiment_mode=ExperimentMode.TRAIN,
                **config["train_env_interface_args"],
            )

            self.train_env_interface = self.create_env_interface(
                env_interface_class, env_interface_args
            )
        else:
            self.train_env_interface = None

        # Initialize eval environment interfaces if needed
        if config["do_eval"]:
            env_interface_class = config["eval_env_interface_class"]
            env_interface_args = dict(
                env=self.env,
                transform=environment["transform"],
                experiment_mode=ExperimentMode.EVAL,
                **config["eval_env_interface_args"],
            )

            self.eval_env_interface = self.create_env_interface(
                env_interface_class, env_interface_args
            )
        else:
            self.eval_env_interface = None

    def create_env_interface(self, env_interface_class, env_interface_args):
        """Environment interface used to collect data from environment observations.

        Args:
            env_interface_class: The class of the environment interface.
            env_interface_args: The arguments for the environment interface.

        Returns:
            The instantiated environment interface.

        Raises:
            TypeError: If `env_interface_class` is not a subclass of
                `Interface`
        """
        # training and validation are just different environment interfaces
        if not issubclass(env_interface_class, Interface):
            raise TypeError("env_interface_class must be Interface (for now)")

        return env_interface_class(
            **env_interface_args,
            rng=self.rng,
            seed=self.config["seed"],
        )

    def init_counters(self):
        # Initialize time stamp variables for logging
        self.total_train_steps = 0
        self.total_eval_steps = 0
        self.env_interface = None
        self.eval_epochs = 0
        self.train_epochs = 0

    @property
    def logger_args(self) -> LoggerArgs:
        """Get current status of counters for the logger.

        Returns:
            The current experiment state.
        """
        current_rng_seed = (
            self._rng_seed_history[-1]
            if self._rng_seed_history
            else self.config["seed"]
        )
        # FIXME: 'target' attribute is specific to `OneObjectPerEpisodeInterface`
        target = None
        if isinstance(self.env_interface, OneObjectPerEpisodeInterface):
            target = self.env_interface.primary_target
        return LoggerArgs(
            episode_steps=self._recognition_ctx.step,
            matching_steps=self._recognition_ctx.matching_steps,
            total_train_steps=self.total_train_steps,
            train_episodes=self.train_episodes,
            train_epochs=self.train_epochs,
            total_eval_steps=self.total_eval_steps,
            eval_episodes=self.eval_episodes,
            eval_epochs=self.eval_epochs,
            episode_seed=current_rng_seed,
            target=target,
        )

    def init_loggers(
        self, logging_config: dict[str, Any], telemetry_config: dict[str, Any]
    ) -> None:
        """Initialize logger and telemeter with specified log level.

        Args:
            logging_config: Logging configuration.
            telemetry_config: Telemetry configuration.
        """
        if telemetry_config:
            telemetry_config["version"] = 1
            telemetry_config["disable_existing_loggers"] = False
            logging.config.dictConfig(
                cast("dict", OmegaConf.to_container(telemetry_config, resolve=True))
                if OmegaConf.is_config(telemetry_config)
                else telemetry_config
            )

        # Unpack individual logging arguments
        self.python_log_level = logging_config["python_log_level"]
        self.log_to_file = logging_config["python_log_to_file"]
        self.log_to_stderr = logging_config["python_log_to_stderr"]
        self.output_dir = Path(logging_config["output_dir"])
        self.run_name = logging_config["run_name"]

        self.output_dir.mkdir(exist_ok=True, parents=True)

        # Treat as root logger
        logger.propagate = False

        # Clear any existing tpb.monty logger handlers
        for handler in logger.handlers:
            logger.removeHandler(handler)

        # Create basic python logging handlers
        python_logging_handlers: list[logging.Handler] = []
        if self.log_to_file:
            python_logging_handlers.append(
                logging.FileHandler(self.output_dir / "log.txt", mode="w")
            )
        if self.log_to_stderr:
            handler = logging.StreamHandler()
            handler.setFormatter(
                logging.Formatter(
                    fmt="%(levelname)s:%(name)s:%(funcName)s:%(lineno)d:%(message)s"
                )
            )
            python_logging_handlers.append(handler)

        logger.setLevel(self.python_log_level)
        for handler in python_logging_handlers:
            logger.addHandler(handler)

        logger.info("logger initialized")
        logger.debug(pprint.pformat(self.config))

        # Allow loading additional Python logging configurations from the
        # Hydra configuration.
        final_config = {
            # Specify some defaults so we don't have to remember to configure
            # them in Hydra.
            "version": 1,
            # TODO: This can be removed if we configure all the loggers via
            #   the dictConfig call below.
            "incremental": True,
        }
        final_config.update(logging_config)
        logging.config.dictConfig(final_config)

    def init_monty_data_loggers(self, logging_config: dict[str, Any]) -> None:
        """Initialize Monty data loggers.

        Args:
            logging_config: Logging configuration.
        """
        self.monty_logger = logging_config["monty_data_logger"]
        self.logs_to_wandb = False
        has_detailed_logger = False
        for handler in self.monty_logger.handlers:
            if isinstance(handler, WandbWrapper):
                self.logs_to_wandb = True
                handler.wandb_init(run_name=self.run_name, config=self.config)
                for wandb_handler in handler.wandb_handlers:
                    if wandb_handler.log_level() == "DETAILED":
                        has_detailed_logger = True
            elif handler.log_level() == "DETAILED":
                has_detailed_logger = True

        for lm in self.model.learning_modules:
            lm.has_detailed_logger = has_detailed_logger

        if has_detailed_logger:
            for sm in self.model.sensor_modules:
                if hasattr(sm, "save_raw_obs") and not sm.save_raw_obs:
                    logger.warning(
                        "You are using a DETAILED logger with sensor module "
                        f"{sm.sensor_module_id} but 'save_raw_obs' is False. "
                        "Consider setting 'save_raw_obs' to True to log and visualize "
                        "the SM RGB raw values."
                    )

        if "log_parallel_wandb" in logging_config:
            self.monty_logger.use_parallel_wandb_logging = logging_config[
                "log_parallel_wandb"
            ]
        # Instantiate logging callback handler for custom monty loggers
        self.logger_handler = LoggingCallbackHandler(
            self.monty_logger, self.model, output_dir=self.output_dir
        )

    def get_epoch_state(self):
        if self.experiment_mode is ExperimentMode.TRAIN:
            epoch = self.train_epochs
            episode = self.train_episodes
        else:
            epoch = self.eval_epochs
            episode = self.eval_episodes

        return self.experiment_mode, epoch, episode

    def _create_monty(self) -> None:
        """Create a Monty model from dehydrated config.

        **WARNING:** `self._monty_cfg` must be initialized
        with the dehydrated config before calling this method.

        Raises:
            ValueError: If `self._monty_cfg` is not initialized
        """
        if self._monty_cfg is None:
            raise ValueError("`self._monty_cfg` is not initialized")

        # create a shallow `dict` so we can use `pop()` to remove consumed elements
        config = dict(self._monty_cfg)
        instantiate = hydra.utils.instantiate

        learning_modules = instantiate(config.pop("learning_modules"))
        for lm_id, lm in learning_modules.items():
            lm.learning_module_id = lm_id
            if self._recreation_mode:
                lm.init_from_ltm()  # TODO: init should have already done everything

        sensor_modules = instantiate(config.pop("sensor_modules"))
        motor_system = instantiate(config.pop("motor_system"))

        # Create mapping between sensor modules, learning modules and agents
        sm_to_lm_matrix = instantiate(config.pop("sm_to_lm_matrix"))
        lm_to_lm_matrix = instantiate(config.pop("lm_to_lm_matrix"))
        lm_to_lm_vote_matrix = instantiate(config.pop("lm_to_lm_vote_matrix"))
        sm_to_agent_dict = instantiate(config.pop("sm_to_agent_dict"))

        attention_system_config = config.pop("attention_system", None)
        if attention_system_config is not None:
            attention_system = instantiate(attention_system_config)
        else:
            attention_system = None

        # Create monty model
        monty_args = config.pop("monty_args", {})
        monty_class = config.pop("monty_class")
        model = monty_class(
            sensor_modules=list(sensor_modules.values()),
            learning_modules=list(learning_modules.values()),
            motor_system=motor_system,
            sm_to_agent_dict=sm_to_agent_dict,
            sm_to_lm_matrix=sm_to_lm_matrix,
            lm_to_lm_matrix=lm_to_lm_matrix,
            lm_to_lm_vote_matrix=lm_to_lm_vote_matrix,
            attention_system=attention_system,
            # Pass any leftover configuration parameters downstream to monty_class
            **config,
            **monty_args,
        )
        self.model = model

    def _snapshot_monty(self) -> None:
        """Capture episodic state of Monty model."""
        self._monty_memo = self.model.snapshot()

    def _restore_monty(self) -> None:
        """Recreate episodic state of Monty model."""
        if self._recreation_mode:
            # TODO: we _should_ be able to create Monty _outside_ this condition
            if self._monty_memo:
                self._create_monty()
                self.model.restore(self._monty_memo)
            self.logger_handler.model = self.model
        else:
            self.model.reset()
        self.model.set_experiment_mode(self.experiment_mode)

    def pre_episode(self) -> PreEpisodeResult:
        """Call pre_episode on elements in experiment and set mode.

        Returns:
            PreEpisodeResult: Indicates whether to proceed with the episode.
        """
        self._recognition_ctx = RecognitionContext(mode=self.experiment_mode)

        if self.experiment_mode is ExperimentMode.TRAIN:
            logger.info(
                f"running train epoch {self.train_epochs} "
                f"train episode {self.train_episodes}"
            )
        else:
            logger.info(
                f"running eval epoch {self.eval_epochs} "
                f"eval episode {self.eval_episodes}"
            )

        self.reset_episode_rng()

        self._restore_monty()

        self.env_interface.pre_episode(self.rng)

        if self._supervised_detections is not None:
            # if it's the first time this object is shown, save its location. This is
            # needed to provide the correct offset from the learned model when
            # supervising.
            self._supervised_detections.record_first_location(
                self.env_interface.primary_target
            )

        self.logger_handler.pre_episode(self.logger_args)

        if self.show_sensor_output:
            self.live_plotter.initialize_online_plotting()

        return PreEpisodeResult()

    def try_run_episode(self) -> None:
        """Try to run an episode, depending on pre_episode setup."""
        result = self.pre_episode()
        if not result.proceed:
            return
        self.run_episode_steps()
        self.post_episode()

    def run_episode_steps(self) -> None:
        """Runs the steps of an episode.

        At each step, observations are collected from the env_interface and either
        passed to the model or sent directly to the motor system. We also check if a
        terminal condition was reached at each step and increment step counters.
        """
        ctx = RuntimeContext(rng=self.rng)
        actions: list[Action] = []
        while not self._recognition_complete():
            actions = self.run_step(ctx, self._recognition_ctx.step, actions)
            self._recognition_ctx.step += 1
            if self._should_update_step_counter():
                if StepType(self.model.step_type) is StepType.EXPLORING:
                    self._recognition_ctx.exploring_steps += 1
                else:
                    self._recognition_ctx.matching_steps += 1
        if self._recognition_ctx.step < 3:
            logger.warning("Episode only ran %d steps!", self._recognition_ctx.step)
        else:
            logger.info("Episode ran %d steps.", self._recognition_ctx.step)

    def _recognition_complete(self) -> bool:
        result = self._recognition_strategy(
            self._recognition_ctx,
            self.model.learning_modules,
            StepType(self.model.step_type),
        )
        if result.start_exploring:
            self.model.switch_to_exploratory_step()
        if result.time_out_lms:
            self.model.deal_with_time_out()
        return result.is_done

    def _should_update_step_counter(self: Self) -> bool:
        """Determine if the step counter should be updated.

        Captures the current convention that for `MontyForGraphMatching`, the step
        counter is only updated if any LMs have been updated. In other cases, for
        example `MontyBase` during tests, step counters are always updated.

        Returns:
            True if the step counter should be updated, False otherwise.
        """
        if isinstance(self.model, MontyForGraphMatching):
            return self.model.check_if_any_lms_updated()

        return True

    def run_step(
        self, ctx: RuntimeContext, step: int, actions: list[Action]
    ) -> list[Action]:
        """Runs a single step.

        Args:
            ctx: The runtime context.
            step: The index of the step within the episode.
            actions: The actions to take in the environment before observing.

        Returns:
            The actions to take in the environment at the next step.
        """
        observations, proprioceptive_state = self.env_interface.step(actions)

        self._fixme_generate_live_plot_frame(observations, step)

        actions = self.model.step(ctx, observations, proprioceptive_state)
        return self._step_hook(
            ctx,
            self.model,
            step,
            observations,
            actions,
        )

    def _fixme_generate_live_plot_frame(
        self, observations: Observations, step: int
    ) -> None:
        if not self.show_sensor_output:
            return

        is_saccade_on_image_data_loader = isinstance(
            self.env_interface, SaccadeOnImageInterface
        )
        self.live_plotter.show_observations(
            *self.live_plotter.hardcoded_assumptions(observations, self.model),
            step,
            is_saccade_on_image_data_loader,
        )

    def post_episode(self) -> None:
        """Call post_episode on elements in experiment and increment counters.

        General order of post episode should be:
            logger_handler.post_episode
            model.post_episode
            increment counters
            env_interface.post_episode
        If the logger_handler is called later it will not log the correct
        episode ID and target object. If model.post_episode is called before the
        logger we have already updated the target to graph mapping and will never
        get 'confused'/'FP'.
        """
        self._overwrite_detected_objects()
        self.logger_handler.post_episode(self.logger_args)

        self._update_lm_memories()
        self._snapshot_monty()

        if self.experiment_mode is ExperimentMode.TRAIN:
            self.train_episodes += 1
            self.total_train_steps += self._recognition_ctx.step
        else:
            self.eval_episodes += 1
            self.total_eval_steps += self._recognition_ctx.step

        # move down here, otherwise env_interface.primary_target is already changed
        self.env_interface.post_episode()

    def _overwrite_detected_objects(self) -> None:
        """Tell supervised LMs the object and pose of the primary target.

        This happens just before the LMs update their memory, so that supervised LMs
        store the episode under the ground truth label and pose.
        """
        if self._supervised_detections is None:
            return
        target = self.env_interface.primary_target
        for lm_index, lm in enumerate(self.model.learning_modules):
            if self._lm_memory[lm.learning_module_id] is LMMemory.SUPERVISED:
                detected = self._supervised_detections.detected_object(lm_index, target)
                lm.overwrite_detected_object(detected)

    def _update_lm_memories(self) -> None:
        """Ask each LM that is not frozen to update its long-term memory."""
        for lm in self.model.learning_modules:
            if self._lm_memory[lm.learning_module_id] is LMMemory.FROZEN:
                continue
            lm.update_ltm_from_stm()
            lm.fixme_update_ground_truth()

    def run_epoch(self):
        """Run epoch -> Run one episode for each object."""
        self.pre_epoch()
        if isinstance(self.env_interface, SaccadeOnImageFromStreamInterface):
            try:
                while True:
                    self.try_run_episode()
            except KeyboardInterrupt:
                logger.info("Data streaming interrupted. Stopping experiment.")
        elif isinstance(self.env_interface, SaccadeOnImageInterface):
            num_episodes = len(self.env_interface.scenes)
            for _ in range(num_episodes):
                self.try_run_episode()
        elif isinstance(self.env_interface, OneObjectPerEpisodeInterface):
            for object_name in self.env_interface.object_names:
                logger.info(f"Running a simulation to model object: {object_name}")
                self.try_run_episode()
        else:
            logger.info("Running single episode")
            self.try_run_episode()

        self.post_epoch()

    def pre_epoch(self) -> None:
        """Set environment interface and call sub pre_epoch functions."""
        if self.experiment_mode is ExperimentMode.TRAIN:
            logger.info(f"running train epoch {self.train_epochs}")
        else:
            logger.info(f"running eval epoch {self.eval_epochs}")
        self.env_interface = self.train_env_interface
        if self.experiment_mode is not ExperimentMode.TRAIN:
            self.env_interface = self.eval_env_interface

        self.env_interface.pre_epoch()
        self.logger_handler.pre_epoch(self.logger_args)

    def post_epoch(self) -> None:
        """Call sub post_epoch functions and save state dict."""
        # NOTE: maybe an option not to save everything every epoch?
        self.save_state_dir(output_dir=self.output_dir / f"{self.train_epochs}")
        self.logger_handler.post_epoch(self.logger_args)

        if self.experiment_mode is ExperimentMode.TRAIN:
            self.train_epochs += 1
            self.train_env_interface.post_epoch()
        else:
            self.eval_epochs += 1
            self.eval_env_interface.post_epoch()

    def run(self) -> None:
        """Run the experiment."""
        if self.do_train:
            self.train()

        if self.do_eval:
            self.evaluate()

    def train(self) -> None:
        """Run n_train_epochs."""
        logger.info(f"running {self.n_train_epochs} train epochs")
        self.experiment_mode = ExperimentMode.TRAIN
        self.logger_handler.pre_train(self.logger_args)
        self.model.set_experiment_mode(self.experiment_mode)
        for _ in range(self.n_train_epochs):
            self.run_epoch()
        self.logger_handler.post_train(self.logger_args)

    def evaluate(self) -> None:
        """Run n_eval_epochs."""
        logger.info(f"running {self.n_eval_epochs} eval epochs")
        self.experiment_mode = ExperimentMode.EVAL
        # TODO: check that number of eval epochs is at least as many as length
        # of environment interface number of rotations
        self.logger_handler.pre_eval(self.logger_args)
        self.model.set_experiment_mode(self.experiment_mode)
        for _ in range(self.n_eval_epochs):
            self.run_epoch()
        self.logger_handler.post_eval(self.logger_args)

    def state_dict(self):
        """Return state_dict with total steps."""
        return dict(
            total_train_steps=self.total_train_steps,
            train_episodes=self.train_episodes,
            train_epochs=self.train_epochs,
            total_eval_steps=self.total_eval_steps,
            eval_episodes=self.eval_episodes,
            eval_epochs=self.eval_epochs,
            time_stamp=datetime.datetime.now(),
        )

    def save_state_dir(self, output_dir=None):
        """Save state of experiment and model to the filesystem."""
        model_state_dict = self.model.state_dict()
        exp_state_dict = self.state_dict()
        output_dir = output_dir if output_dir is not None else self.output_dir
        output_dir.mkdir(exist_ok=True, parents=True)
        # When performing evaluation with parallel runs on a remote server
        # (assumed if we are using parallel wandb logging), then don't save models;
        # these can fill a huge amount of hard-disk memory before they are cleaned up
        # at the end of the experiment, and currently the model won't be changing
        # during evaluation
        # TODO can consider a save frequency for training as well; e.g. currently
        # with training from scratch, we save +++ data
        if (
            self.experiment_mode is ExperimentMode.EVAL
            and self.monty_logger.use_parallel_wandb_logging
        ):
            pass
        else:
            logger.info(f"saving model to {output_dir}")
            torch.save(model_state_dict, output_dir / "model.pt")
            torch.save(exp_state_dict, output_dir / "exp_state_dict.pt")
            torch.save(self.config, output_dir / "config.pt")

    def load_state_dir(self, load_dir):
        """Load state of previous experiment from the filesystem."""
        load_dir = Path(load_dir)
        model_state_dict = torch.load(load_dir / "model.pt", weights_only=False)
        exp_state_dict = torch.load(load_dir / "exp_state_dict.pt", weights_only=False)
        config = torch.load(load_dir / "config.pt", weights_only=False)
        state_dict_keys = self.state_dict().keys()

        self.model.load_state_dict(model_state_dict)
        self.config = config
        for k in state_dict_keys:
            setattr(self, k, exp_state_dict[k])

    def close(self) -> None:
        self._step_hook.close()

        env = getattr(self, "env", None)
        if env is not None:
            env.close()
            self.env = None

        # Close monty logging
        self.logger_handler.close(self.logger_args)

        # Close python logging
        for handler in logger.handlers:
            logger.debug(f"Removing and closing python log handler: {handler}")
            logger.removeHandler(handler)
            handler.close()

    def __enter__(self) -> Self:
        """Context manager entry method.

        Returns:
            MontyExperiment self to allow assignment in a with statement.
        """
        self.setup_experiment(self.config)
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback) -> Literal[False]:
        """Context manager exit method.

        Ensure that we always close the environment if necessary.

        Returns:
            Whether to suppress any exceptions that were raised.
        """
        self.close()
        return False  # don't silence exceptions inside the with block
