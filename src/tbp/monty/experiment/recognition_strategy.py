# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, Self

from tbp.monty import telemetry
from tbp.monty.experiment.match_criteria import MatchCriterion as Criterion
from tbp.monty.frameworks.models.abstract_monty_classes import LearningModule
from tbp.monty.telemetry.schemas import TelemetryEvent

__all__ = [
    "Any",
    "MatchCriterion",
    "MaxTotalSteps",
    "MaximumSteps",
    "MinStepsMaxTotalSteps",
    "MinimumLMs",
    "NaiveScan",
    "ObjectRecognition",
    "RecognitionContext",
    "RecognitionResult",
    "RecognitionStrategy",
    "TerminalConditions",
]

logger = logging.getLogger(__name__)
telemeter = telemetry.getTelemeter(__name__)


@dataclass
class RecognitionContext:
    """Experiment counters and limits."""

    step: int = 0
    """The current step number."""

    matching_steps: int = 0
    """Count of matching steps taken."""


@dataclass
class RecognitionResult:
    """Aggregated result from the RecognitionStrategy."""

    is_done: bool = False
    """A terminal condition has been reached."""

    time_out_lms: bool = False
    """Request to time-out LMs that are not done yet."""


class RecognitionStrategy(Protocol):
    """Decides what constitutes "recognition" in an Experiment.

    Each Learning Module determines its own Recognition Status independently of the
    others. The RecognitionStrategy turns the per-LM status into the single decision
    of whether Monty has recognized the object.
    """

    def __call__(
        self: Self,
        ctx: RecognitionContext,
        learning_modules: Sequence[LearningModule],
    ) -> RecognitionResult:
        """Apply this strategy to produce a Recognition Result from per-LM status.

        Args:
            ctx: The Experiment counters and limits.
            learning_modules: The sequence of Learning Modules to be queried.

        Returns:
            An aggregate Recognition Result based on this strategy.
        """
        ...


class MinStepsMaxTotalSteps(RecognitionStrategy):
    """Recognition strategy that is not done while `matching_steps < min_steps`.

    The primary purpose of this strategy is to return `is_done = False`
    until at least `min_steps` have been taken. It includes
    a `step >= max_total_steps` check to return `is_done = True` when
    `matching_steps` fails to increment sufficiently over `max_total_steps` steps.
    """

    _wrapped: RecognitionStrategy
    """The strategy _wrapped_ and possibly overridden by this strategy."""

    _min_steps: int
    """The minimum matching steps to take."""

    _max_total_steps: int
    """The maximum number of steps before forcing termination."""

    def __init__(
        self: Self,
        wrapped: RecognitionStrategy,
        min_steps: int = 0,
        max_total_steps: int = 1,
    ) -> None:
        """Initialize the strategy.

        Args:
            wrapped: The strategy _wrapped_ and possibly overridden by this strategy.
            min_steps: The minimum matching steps to take.
            max_total_steps: The maximum number of steps before forcing termination.

        Raises:
            ValueError:
                - If `min_steps` is negative.
                - If `max_total_steps` is not positive.
                - If `min_steps > max_total_steps`.
        """
        if min_steps < 0:
            raise ValueError("min_steps must be non-negative")
        if max_total_steps <= 0:
            raise ValueError("max_total_steps must be positive")
        if min_steps > max_total_steps:
            raise ValueError("min_steps must be less than or equal to max_total_steps")

        self._wrapped = wrapped
        self._min_steps = min_steps
        self._max_total_steps = max_total_steps

    def __call__(
        self: Self,
        ctx: RecognitionContext,
        learning_modules: Sequence[LearningModule],
    ) -> RecognitionResult:
        wrapped = self._wrapped(ctx, learning_modules)
        if ctx.step >= self._max_total_steps:
            result = RecognitionResult(is_done=True, time_out_lms=True)
        elif ctx.matching_steps < self._min_steps:
            result = RecognitionResult(is_done=False, time_out_lms=wrapped.time_out_lms)
        else:
            result = wrapped

        if result.is_done:
            logger.info(
                "MinStepsMaxTotalSteps is done, with step=%d matching_steps=%d",
                ctx.step,
                ctx.matching_steps,
            )
            lms = {
                str(lm.learning_module_id): lm.recognition_status
                for lm in learning_modules
            }
            telemeter.info(
                TelemetryEvent(
                    kind="TerminalCondition",
                    model=dict(lms=lms),
                    ctx=ctx,
                    result=result,
                )
            )

        return result


class MaxTotalSteps(RecognitionStrategy):
    """`step >= max_total_steps`."""

    _max_total_steps: int
    """The maximum number of steps before terminating the episode."""

    def __init__(self: Self, max_total_steps: int) -> None:
        """Initialize the strategy.

        Args:
            max_total_steps: The maximum number of steps before terminating the episode.

        Raises:
            ValueError: If `max_total_steps` is not positive.
        """
        if max_total_steps <= 0:
            raise ValueError("max_total_steps must be positive")
        self._max_total_steps = max_total_steps

    def __call__(
        self: Self,
        ctx: RecognitionContext,
        learning_modules: Sequence[LearningModule],  # noqa: ARG002
    ) -> RecognitionResult:
        is_done = ctx.step >= self._max_total_steps
        if is_done:
            logger.info("MaxTotalSteps is done, with step=%d", ctx.step)
        return RecognitionResult(is_done=is_done, time_out_lms=is_done)


class MaximumSteps(RecognitionStrategy):
    """`ctx.matching_steps >= max_steps`."""

    _max_steps: int
    """The maximum matching steps to take."""

    def __init__(self: Self, max_steps: int) -> None:
        """Initialize the strategy.

        Args:
            max_steps: The maximum matching steps to take.

        Raises:
            ValueError: If `max_steps` is not positive.
        """
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")

        self._max_steps = max_steps

    def __call__(
        self: Self,
        ctx: RecognitionContext,
        learning_modules: Sequence[LearningModule],  # noqa: ARG002
    ) -> RecognitionResult:
        is_done = ctx.matching_steps >= self._max_steps
        result = RecognitionResult(
            is_done=is_done,
            time_out_lms=is_done,
        )
        if result.is_done:
            logger.info(
                "MaximumSteps is done, with ctx.matching_steps=%d",
                ctx.matching_steps,
            )
        return result


class MatchCriterion(RecognitionStrategy):
    """The `learning_modules` meet the configured `criterion`."""

    _criterion: Criterion
    """The criterion the learning modules must satisfy."""

    def __init__(self: Self, criterion: Criterion) -> None:
        """Initialize the strategy with the given match criterion.

        Args:
            criterion: The criterion the learning modules must satisfy.
        """
        self._criterion = criterion

    def __call__(
        self: Self,
        ctx: RecognitionContext,  # noqa: ARG002
        learning_modules: Sequence[LearningModule],
    ) -> RecognitionResult:
        terminal_states: dict[str, str | None] = {
            lm.learning_module_id: lm.terminal_state for lm in learning_modules
        }
        is_done = self._criterion(terminal_states)
        if is_done:
            logger.info(
                "MatchCriterion is done, with terminal_states=%s",
                terminal_states,
            )
        return RecognitionResult(is_done=is_done, time_out_lms=is_done)


class MinimumLMs(RecognitionStrategy):
    """`min_lms` have reached a conclusion."""

    _min_lms: int
    """The minimum number of LMs that must reach a conclusion."""

    def __init__(self: Self, min_lms: int) -> None:
        """Initialize the strategy.

        Args:
            min_lms: The number of Learning Modules that must reach a conclusion for
                the strategy to be satisfied.

        Raises:
            ValueError: If `min_lms` is not positive.
        """
        if min_lms <= 0:
            raise ValueError("min_lms must be positive")

        self._min_lms = min_lms

    def __call__(
        self: Self,
        ctx: RecognitionContext,  # noqa: ARG002
        learning_modules: Sequence[LearningModule],
    ) -> RecognitionResult:
        num_matched = sum(
            1 for lm in learning_modules if lm.recognition_status.conclusion is not None
        )
        is_done = num_matched >= self._min_lms
        if is_done:
            logger.info("MinimumLMs is done, with num_matched=%d", num_matched)
        return RecognitionResult(is_done=is_done)


class NaiveScan(RecognitionStrategy):
    """`steps >= step_limit`, with `step_limit` derived from `fixed_amount`.

    The `step_limit` is the number of steps the Naive Scan motor policy takes
    before its spiral completes.
    """

    _step_limit: int
    """The maximum number of steps before terminating the episode."""

    def __init__(self: Self, fixed_amount: int) -> None:
        """Initialize the strategy.

        Args:
            fixed_amount: The Naive Scan step size.

        Raises:
            ValueError: If `fixed_amount` is not positive.
        """
        if fixed_amount <= 0:
            raise ValueError("fixed_amount must be positive")

        k = math.ceil(90 / fixed_amount)  # (>=90)->1, 10->9, 5->18, 1->90
        self._step_limit = k * (k - 1) + 1  # 1->1, 9->73, 18->307, 90->8011

    def __call__(
        self: Self,
        ctx: RecognitionContext,
        learning_modules: Sequence[LearningModule],  # noqa: ARG002
    ) -> RecognitionResult:
        is_done = ctx.step >= self._step_limit
        if is_done:
            logger.info("NaiveScan is done, with step=%d", ctx.step)
        return RecognitionResult(is_done=is_done)


class ObjectRecognition(RecognitionStrategy):
    """Determine terminal conditions for object recognition experiments.

    Terminal conditions include:
    - `ctx.matching_steps >= max_steps`
    - `ctx.step >= max_total_steps`
    """

    _max_steps: int
    """The maximum matching steps to take."""

    _max_total_steps: int
    """The maximum total number of steps before terminating."""

    def __init__(self: Self, max_steps: int, max_total_steps: int) -> None:
        """Initialize the strategy.

        Args:
            max_steps: The maximum matching steps to take.
            max_total_steps: The maximum total number of steps before terminating.

        Raises:
            ValueError: If `max_steps` or `max_total_steps` are not positive.
        """
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")

        if max_total_steps <= 0:
            raise ValueError("max_total_steps must be positive")

        self._max_steps = max_steps
        self._max_total_steps = max_total_steps

    def __call__(
        self: Self,
        ctx: RecognitionContext,
        learning_modules: Sequence[LearningModule],  # noqa: ARG002
    ) -> RecognitionResult:
        if ctx.matching_steps >= self._max_steps:
            result = RecognitionResult(is_done=True, time_out_lms=True)
            logger.info(
                "ObjectRecognition is done, with ctx.matching_steps=%d",
                ctx.matching_steps,
            )
        elif ctx.step >= self._max_total_steps:
            result = RecognitionResult(is_done=True, time_out_lms=True)
            logger.info("ObjectRecognition is done, with step=%d", ctx.step)
        else:
            result = RecognitionResult()
        return result


class TerminalConditions(RecognitionStrategy):
    """The learning modules reach a terminal state after `min_steps` matching steps.

    Terminal conditions include:
    - all learning modules have reached "no_match"
    - the configured `match_criterion` is satisfied by the learning modules that
      have reached "match"

    Nothing is checked until `matching_steps > min_steps`. After that, each call
    also asks every learning module to update its terminal condition.

    Note:
        In the future we may want to allow ending an episode when all states are
        either match or no_match. Right now, the match lms will have to convince the
        no_match lms of their detected object and pose for the episode to end which
        may be more difficult if not all LMs know about all objects.
    """

    _match_criterion: Criterion
    """The criterion the learning modules must satisfy."""

    _min_steps: int
    """The matching steps to exceed before checking for terminal conditions."""

    def __init__(self: Self, match_criterion: Criterion, min_steps: int) -> None:
        """Initialize the strategy.

        Args:
            match_criterion: The criterion the learning modules must satisfy.
            min_steps: The matching steps to exceed before checking for terminal
                conditions.

        Raises:
            ValueError: If `min_steps` is negative.
        """
        if min_steps < 0:
            raise ValueError("min_steps must be non-negative")

        self._match_criterion = match_criterion
        self._min_steps = min_steps

    def __call__(
        self: Self,
        ctx: RecognitionContext,
        learning_modules: Sequence[LearningModule],
    ) -> RecognitionResult:
        any_lms_updated = any(
            lm.buffer.get_last_obs_processed() for lm in learning_modules
        )
        if not any_lms_updated:
            return RecognitionResult()

        # No need to check pose consensus if we haven't moved min steps yet.
        if ctx.matching_steps <= self._min_steps:
            return RecognitionResult()

        # Check if all LMs have no match (for example in the first episode when
        # we have no objects in memory yet). If that is the case there is no need to
        # take max_steps or to spend time updating the lms terminal conditions. We could
        # also reset the hypotheses of the no_match LMs to give them another chance to
        # recover.
        if all(lm.terminal_state == "no_match" for lm in learning_modules):
            return RecognitionResult(is_done=True, time_out_lms=True)

        # Check if LMs satisfy the match criterion
        # TODO: we may also want to count no_match as done.
        terminal_states: dict[str, str | None] = {}
        for lm in learning_modules:
            lm.update_terminal_condition()
            logger.debug(
                f"{lm.learning_module_id} has terminal state: {lm.terminal_state}"
            )
            terminal_states[lm.learning_module_id] = lm.terminal_state

        if self._match_criterion(terminal_states):
            logger.info("\n\nMONTY DETECTED MATCH\n\n")
            return RecognitionResult(is_done=True, time_out_lms=True)

        return RecognitionResult()


class Any(RecognitionStrategy):
    """Combine multiple terminal conditions for Experiments.

    Terminal condition is reached if _any_ `RecognitionStrategy` says so.
    """

    _strategies: Sequence[RecognitionStrategy]
    """The strategies to check (in order)."""

    def __init__(self: Self, strategies: Sequence[RecognitionStrategy]) -> None:
        """Initialize the strategy.

        Args:
            strategies: The strategies to check (in order).

        Raises:
            ValueError: If `len(strategies) < 1`.
        """
        if len(strategies) < 1:
            raise ValueError("no strategies to check")

        self._strategies = strategies

    def __call__(
        self: Self,
        ctx: RecognitionContext,
        learning_modules: Sequence[LearningModule],
    ) -> RecognitionResult:
        result = RecognitionResult()
        for strategy in self._strategies:
            rr = strategy(ctx, learning_modules)
            result = RecognitionResult(
                is_done=result.is_done or rr.is_done,
                time_out_lms=result.time_out_lms or rr.time_out_lms,
            )
            if result.is_done:
                break
        if result.is_done:
            logger.info("Any is done, with %s", result)
        return result
