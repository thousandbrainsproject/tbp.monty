# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""The Result type for use with tbp.monty.

There are four cases of return values and control flow that are worth noting here:

1. Value
2. Option
3. Result
4. raise

Returning a value is the usual way to return a successful output::

    def zero() -> int:
        return 0

However, sometimes the output may not be straightforward, and we need a way to represent
those outcomes. This is where Option, Result, and raise come in.

Use an Option (``T | None``) when the absence explains itself, such as when a value may
or may not be present::

    def first_even(items: list[int]) -> int | None:
        for item in items:
            if item % 2 == 0:
                return item
        return None

Use a Result if an error can happen in a correct program running on real data::

    class PercentError(Enum):
        NOT_A_WHOLE_NUMBER = "not_a_whole_number"
        GREATER_THAN_100 = "greater_than_100"

    def parse_percent(text: str) -> Result[int, PercentError]:
        if not text.isdecimal():
            return Err(PercentError.NOT_A_WHOLE_NUMBER)
        percent = int(text)
        if percent > 100:
            return Err(PercentError.GREATER_THAN_100)
        return Ok(percent)

Use raise when the error means the program itself is wrong, such as a caller passing an
invalid argument::

    def make_patch(size: int) -> list[float]:
        if size <= 0:
            raise ValueError(f"size must be positive, got {size}")
        return [0.0] * size
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Ok[T]:
    value: T


@dataclass(frozen=True, slots=True)
class Err[E]:
    value: E


type Result[T, E] = Ok[T] | Err[E]
