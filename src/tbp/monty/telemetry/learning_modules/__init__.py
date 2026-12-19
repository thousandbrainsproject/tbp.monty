# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Telemetry for learning modules.

Allows LMs to emit parts of their state as telemetry events, and for receivers to
recreate a partial copy of each LM from those events.

1. Define the state to report::

    class MyLMState(LMStateUpdate):
        my_var: str

        @classmethod
        def from_graph_lm(cls, lm: GraphLM) -> Self:
            return cls(my_var=lm.some_var)

2. Emit it from within the learning module::

    telemeter = telemetry.getTelemeter(__name__)
    telemeter.info(MyLMState.make_event(lm))

3. Create a tracker before the events are emitted, then read the latest state::

    lm_tracker = LMTelemetryTracker()
    ...
    state = lm_tracker.get_state(lm.learning_module_id, MyLMState)

`LMTelemetryTracker` only listens to events emitted from the `graph_matching` module. If
your LM emits from another module, override `logger_names` in a subclass to include it.

`MontyExperiment` already has its own tracker.

Events below the telemeter's log level are dropped, so ``info`` events only arrive if
that level is enabled. See `tbp.monty.telemetry` for how to configure it.
"""
