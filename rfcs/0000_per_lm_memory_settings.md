- Start Date: 2026-12-04
- RFC PR: (leave this empty, it will be filled in after RFC is merged)

# Summary

An experiment needs to control whether and how each learning module (LM) updates its memory. Today that control is spread over the experiment mode (`TRAIN` or `EVAL`), the experiment class, and Monty's step type (matching or exploration), and each of these is a single value applied to all LMs. That is the wrong level of abstraction for a system in which LMs may have different roles.

Compositional pretraining is the clearest example. The parent LM needs a label, so we run the [pretraining experiment](https://github.com/thousandbrainsproject/tbp.monty/blob/79b55410e9ebe1fa2ff16731df2b80047cc96ce5/src/tbp/monty/frameworks/experiments/pretraining_experiments.py#L28). This [puts every LM in training](https://github.com/thousandbrainsproject/tbp.monty/blob/79b55410e9ebe1fa2ff16731df2b80047cc96ce5/src/tbp/monty/frameworks/experiments/pretraining_experiments.py#L139-L141), although the child LMs should only recognize their objects and keep their models unchanged. The code and the configs contain several workarounds for cases like this. They control when all of Monty [switches from matching to exploration](https://github.com/thousandbrainsproject/tbp.monty/blob/79b55410e9ebe1fa2ff16731df2b80047cc96ce5/src/tbp/monty/frameworks/experiments/monty_experiment.py#L540-L541) in the middle of an episode, or undo the effect of a global setting on the LMs it should not have applied to, such as [wiping the child LMs' results](https://github.com/thousandbrainsproject/tbp.monty/blob/79b55410e9ebe1fa2ff16731df2b80047cc96ce5/src/tbp/monty/frameworks/experiments/pretraining_experiments.py#L106-L114) before they reach long-term memory.

The proposal is to make this control per LM and to keep it in the experiment. The experiment config has one setting for each LM, `lm_memory`, which determines what the experiment does with the LM's long-term memory when the episode ends. The LM is not aware of the setting. It always runs the same step, and at the end of the episode, the experiment decides whether its memory is updated and how.

- `frozen`: the experiment never updates the LM's models. The LM only does inference. This is what we want during benchmark evaluation runs, and for the child LMs while a parent LM learns in a compositional pretraining experiment.
- `unsupervised`: the experiment tells the LM to update and extend its models with the result of its own inference. This is unsupervised learning.
- `supervised`: the experiment tells the LM to update its models and provides the ground truth label and pose of the object to store them under. Since the result of inference is already given as supervision, the experiment may tell the LM to skip inference to save compute.

With this setting in place, the exploration phase and the mid-episode switch are no longer needed, and I propose removing them. Every LM runs the same step for the whole episode, and the experiment mode is no longer passed to Monty and the LMs. Recognition strategies only decide when the episode ends.

> [!NOTE]
> `unsupervised` is where Monty is heading. `frozen` and `supervised` are settings we need at this stage of the research to track benchmarks, but are likely to go away in the future as we make more progress on unsupervised learning.

# Motivation

Matching or exploration is a single state on Monty, and `TRAIN` or `EVAL` is a single state on the experiment. That was enough while Monty had one LM, or several LMs doing the same job. With LMs in different roles, an experiment has to set these for individual LMs, and today there is no easy way to do that.

Compositional pretraining is a good example of this issue. The parent LM has to be given a label, and the only way to provide labels is to choose `MontySupervisedObjectPretrainingExperiment`. That choice puts the whole experiment in `TRAIN`, which is right for the parent LM, since we want it to learn and update its memory. However, the child LMs already have models of the child objects and should only recognize them, which is what `EVAL` is for. We have no way to configure that. They are put in training together with the parent LM, and we have some hacks to undo these effects, i.e., wipe the memory of the child LMs before they are stored in long term memory. The step type has the same issue. The parent LM is given its label and does not need to infer, so it could run in exploration to save compute. But exploration can only be set for all of Monty, so the parent LM has to keep matching and the inference result is then thrown away.

The behavior of an LM during an episode comes from four settings, and none of them can be set for an individual LM.

- **Experiment mode** (`ExperimentMode.TRAIN` or `EVAL`). The experiment sets it and copies it to Monty and to every LM. It selects which step limits are applied in a recognition strategy, and `update_ltm_from_stm` only writes to memory in `TRAIN`.
- **Experiment class** (`MontySupervisedObjectPretrainingExperiment` or `MontyObjectRecognitionExperiment`). The pretraining class overwrites the LM's result with ground truth at the end of the episode, and starts the episode in exploration if every LM is supervised.
- **Monty step type** (`"matching_step"` or `"exploratory_step"`). It is one value on `MontyBase` for all of Monty. It selects `_matching_step` or `_exploratory_step`, where the latter skips voting.
- **LM step** (`matching_step()` or `exploratory_step()`). Every LM has both methods. The Monty step type decides which one to use.

The last two are easy to confuse. The LM has no step type of its own. Monty holds the name of an LM method as a string and calls `getattr(lm, self.step_type)` on each LM, so a single assignment on Monty changes which method runs on all LMs.

## How the step type is set and updated

![One episode today](0000_per_lm_memory_settings/current-episode.png)

The step type starts as matching and can be changed from three places. (1) The experiment class can switch to exploration before the first step. (2) The recognition strategy can switch during the episode by returning `start_exploring`. (3) Monty switches back to matching on every reset.

![How each experiment is configured today](0000_per_lm_memory_settings/current-routes.png)

Each kind of experiment is a different combination of these settings. Since none of them can be set for one LM, whenever an experiment needs one LM to behave differently from another, something has to be worked around in the code or in the config. The rest of this section goes through many of those workarounds.

In each of these workarounds, a decision that belongs to one LM is made for all of Monty. The code then compensates for the LMs where that decision is wrong.

They also keep learning and inference apart, which goes against where we want Monty to be. Our goal is for every LM to learn and infer at the same time. Today an LM infers until a strategy decides that inference is over, and from then on it only collects observations. During that phase it cannot notice that its hypothesis has become wrong, it does not vote, and what it sends to other LMs, e.g., HL-LM, is stale.

### Starting supervised pretraining in exploration

A supervised LM that is provided a label from the experiment does not need to match to infer the label. [`MontySupervisedObjectPretrainingExperiment.pre_episode`](https://github.com/thousandbrainsproject/tbp.monty/blob/79b55410e9ebe1fa2ff16731df2b80047cc96ce5/src/tbp/monty/frameworks/experiments/pretraining_experiments.py#L78-L81) saves compute by switching all of Monty to exploration before the first step:

```python
# Save compute if we are providing labels to all models, so don't need to
# perform matching parts of LM updates (default is matching_step)
all_lm_ids = [lm.learning_module_id for lm in self.model.learning_modules]
if set(self.supervised_lm_ids) == set(all_lm_ids):
    self.model.switch_to_exploratory_step()
```

The step type cannot be set for one LM, so this can only be applied when all LMs are supervised. If we remove a single LM from `supervised_lm_ids`, every LM does matching, including the supervised ones that don't need it, and the recognition strategy decides when exploration starts.

### Switching the step type from the recognition strategy

A recognition strategy is meant to decide when Monty has recognized the object. In training it has a second role, which is to decide when Monty stops matching. [`MontyForGraphMatchingSetStepTypeAndCheckIfDone`](https://github.com/thousandbrainsproject/tbp.monty/blob/79b55410e9ebe1fa2ff16731df2b80047cc96ce5/src/tbp/monty/experiment/recognition_strategy.py#L617-L626) returns a different result for the same terminal condition depending on the mode:

```python
return RecognitionResult(
    is_done=ctx.mode is ExperimentMode.EVAL
    and ctx.matching_steps > self._min_eval_steps,
    time_out_lms=True,
    start_exploring=ctx.mode is ExperimentMode.TRAIN,
)
```

[`MontyExperiment._recognition_complete`](https://github.com/thousandbrainsproject/tbp.monty/blob/79b55410e9ebe1fa2ff16731df2b80047cc96ce5/src/tbp/monty/frameworks/experiments/monty_experiment.py#L534-L544) then applies it to Monty:

```python
if result.start_exploring:
    self.model.switch_to_exploratory_step()
```

Because of this second role, a strategy has to know which phase Monty is in. Most strategies take `step_type` as an argument and read the mode, and even the ones that only count steps check that Monty is not exploring (`step_type is not StepType.EXPLORING`).

We have complex step limits for the same reason. An episode can be bounded by `min_train_steps`, `min_eval_steps`, `num_exploratory_steps`, `max_train_steps`, `max_eval_steps`, and `max_total_steps`, where the mode and the step type together select which ones apply. `src/tbp/monty/conf/termination/` has many termination Hydra config files, with names such as `any1_min_mfgm_t100e3exp1000_maxt4000e500tot4000` that encode those numbers.

### Preventing the switch in compositional pretraining

When a higher-level LM learns a compositional object, its input is the output of the lower-level LMs, so they have to keep recognizing the child objects for the whole episode. Since the strategy is what switches Monty to exploration, the only way to keep them in matching is to configure a strategy that does not ask for the switch. `supervised_pre_training_cows_large_compositional` has three LMs and uses `any3_any_mfgm_t3e3exp1000_t250e500tot500`:

```yaml
- _target_: tbp.monty.experiment.recognition_strategy.MontyForGraphMatchingSetStepTypeAndCheckIfDone
  match_criterion:
    _target_: tbp.monty.experiment.match_criteria.AnyLMsMatch
    count: 4  # number of LMs + 1
  min_train_steps: 3
  min_eval_steps: 3
  num_exploratory_steps: 1000
```

The count is set to the number of LMs plus one. Three LMs can never produce four matches, so the strategy never asks for the switch and the episode runs in matching until `max_train_steps`. The value 4 is only there to prevent the switch.

It also may not fully work. The strategy [checks for `no_match`](https://github.com/thousandbrainsproject/tbp.monty/blob/79b55410e9ebe1fa2ff16731df2b80047cc96ce5/src/tbp/monty/experiment/recognition_strategy.py#L673-L680) before it looks at the match criterion, so the switch still fires when all three LMs report `no_match`, whatever the count is.

### Raising LM evidence during exploration

When the switch does fire, the lower-level LMs stop updating their hypotheses, and the higher-level LM could lose its input. To prevent that, [`MontyForEvidenceGraphMatching`](https://github.com/thousandbrainsproject/tbp.monty/blob/79b55410e9ebe1fa2ff16731df2b80047cc96ce5/src/tbp/monty/frameworks/models/evidence_matching/model.py#L114-L123) overrides the switch:

```python
def switch_to_exploratory_step(self):
    """Switch to an exploratory step.

    Also set MLH evidence high enough to generate output during exploration.
    """
    super().switch_to_exploratory_step()
    # Make sure the new object ID is communicated to higher-level LMs during
    # exploration.
    for lm in self.learning_modules:
        lm.current_mlh["evidence"] = lm.object_evidence_threshold + 1
```

The evidence of the most likely hypothesis is overwritten with a value chosen to pass a threshold. From then on the LM keeps sending the object ID and pose it had at the moment of the switch. The sensors move on to other parts of the object, and the LM has stopped checking whether its hypothesis still fits the observations, so the higher-level LM learns from output that may no longer be true.

### Wiping the results of the other LMs

To give the higher-level LM a label, the whole experiment has to be a `MontySupervisedObjectPretrainingExperiment`. There is no way to configure the supervision of one LM only. That class runs in `TRAIN`, and in `TRAIN` every LM writes to its memory at the end of the episode, including the lower-level LMs whose models are already learned and should not change.

A second workaround is then needed to undo this for the other LMs. [`_pass_target_info_to_model`](https://github.com/thousandbrainsproject/tbp.monty/blob/79b55410e9ebe1fa2ff16731df2b80047cc96ce5/src/tbp/monty/frameworks/experiments/pretraining_experiments.py#L106-L114) erases what the unsupervised LMs inferred, so that they have nothing to store:

```python
for lm in self.model.learning_modules:
    if lm.learning_module_id in self.supervised_lm_ids:
        lm.detected_object = target.object_name
        ...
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
```

The only way to stop an LM from learning in this experiment is to delete its result. The lower-level LMs spend the episode recognizing child objects, and that result is erased before the memory update and before it can be logged.

### Setting the step type in unsupervised inference

Unsupervised inference does not learn or explore, so it should not need a step type. It still has to set one, because the step type is on Monty. [`MontyForNoResetEvidenceGraphMatching.reset`](https://github.com/thousandbrainsproject/tbp.monty/blob/79b55410e9ebe1fa2ff16731df2b80047cc96ce5/src/tbp/monty/frameworks/models/no_reset_evidence_matching.py#L91-L100) skips most of the base reset, which is the purpose of the class, but has to keep the line that forces Monty back to matching:

```python
# reset terminal state
self.switch_to_matching_step()
self._reset_terminal_states()
```

# Proposal

## One setting per LM

I propose that every LM runs the same step in every episode, and that the decision of whether and how every LM's long-term memory is updated moves to the experiment. We can use one setting per LM in the experiment config, i.e., `lm_memory`, to describe this memory update decision. It has three values.

- `frozen`. The experiment does not update the LM's memory. The LM does inference and its models stay as they are. Benchmark evaluation runs use this for every LM, and so do the lower-level LMs of a hierarchy while a higher-level LM learns from their output.
- `unsupervised`. At the end of the episode, the experiment tells the LM to update its memory with the result of its own inference. If the LM recognized an object, that object's model is extended with what was observed. If it found no match, a new model is stored.
- `supervised`. At the end of the episode, the experiment tells the LM to update its memory and provides the ground truth label and pose to store the model under.

> [!NOTE]
> The values describe what the experiment does with the LM's memory. An LM whose memory is `frozen` still infers on every step, votes, and sends its output to other LMs.

![One episode in the proposed design](0000_per_lm_memory_settings/proposed-episode.png)

All three settings do inference, except that a supervised LM may skip it. The result that inference would produce is provided by the experiment, so the hypothesis update can be skipped to save compute. This is decided by the experiment as well. The caller passes it as an argument to the step, e.g., `step(..., skip_matching=True)`. The difference from exploration is that it applies to one LM, e.g., HL-LM in compositional parent training.

## Configuration

The setting is part of the experiment config, keyed by LM ID. There is no built-in default, so an LM with no entry is an error.

```yaml
experiment:
  config:
    lm_memory:
      learning_module_0: frozen
      learning_module_1: frozen
      learning_module_2: supervised
```

This is compositional pretraining of the parent object, the experiment that needed three of the workarounds above. The lower-level LMs infer for the whole episode and keep their models, and the higher-level LM learns from their output. Nothing has to be wiped, since the lower-level LMs were never asked to update their memory. The termination Hydra config file can go back to describing when the episode should end.

The other experiments are simpler because all their LMs use the same value:

![How each experiment is configured with lm_memory](0000_per_lm_memory_settings/proposed-routes.png)

# What changes in the code

Monty no longer needs a step type. `step_type`, `switch_to_exploratory_step`, `switch_to_matching_step`, and `_exploratory_step` are removed, and each LM has a single `step` method. The one exception is a supervised LM that skips inference. The caller requests this through an argument to `step` that skips the hypothesis update, so no second step type is needed. It is an ablation on the default LM step.

Recognition strategies can be simplified to only deciding when an episode ends. The `step_type` parameter, the `start_exploring` field, and the `exploring_steps` counter can be removed. The six step limits reduce to a minimum, a maximum, and a total, so we need fewer termination Hydra config files.

The experiment mode is no longer passed to Monty, the LMs, and the strategies. The experiment keeps it to select the environment interface and to label logs. Simplifying the logging further is outside the scope of this RFC.

The LM is not aware of the experiment mode, and it only updates its memory when it is asked to. Today [`MontyExperiment.post_episode`](https://github.com/thousandbrainsproject/tbp.monty/blob/79b55410e9ebe1fa2ff16731df2b80047cc96ce5/src/tbp/monty/frameworks/experiments/monty_experiment.py#L618) calls `model.update_ltm()`, which [calls `update_ltm_from_stm()` on every LM](https://github.com/thousandbrainsproject/tbp.monty/blob/79b55410e9ebe1fa2ff16731df2b80047cc96ce5/src/tbp/monty/frameworks/models/monty_base.py#L376-L381), and each LM [checks `self.mode is ExperimentMode.TRAIN`](https://github.com/thousandbrainsproject/tbp.monty/blob/79b55410e9ebe1fa2ff16731df2b80047cc96ce5/src/tbp/monty/frameworks/models/graph_matching.py#L519-L523) before it writes to memory. That check is removed, and the experiment calls the update only for the LMs that are not frozen. For a supervised LM, it also provides the label and pose that the update uses.

The two experiment classes become more similar. `MontyExperiment` provides the label to the LMs that are supervised, and the wipe hack is removed. The pretraining class only keeps the logic that saves models into a pretrained subdirectory.

For the compositional experiments, the workarounds described above can be removed. The lower-level LMs infer for the whole episode, so their output to the higher-level LM is up to date.

Exploration is still useful in unsupervised learning. If an LM reaches `no_match` after a few steps, we don't want it to build a model from only those few observations, so today Monty keeps exploring for `num_exploratory_steps` to collect more observations. I propose removing `num_exploratory_steps` and configuring the recognition strategy with a higher minimum number of steps for unsupervised learning, so that the LMs continue collecting observations. The LMs will also continue to do inference during those steps.

# Drawbacks

Unsupervised learning results will change. Today an LM stores the episode under the object and pose it had when it stopped inferring. In the new design it keeps inferring until the episode ends, so its result can still change in the steps that used to be exploration. Those steps also cost more, because they now include the hypotheses updates. Supervised pretraining is not affected by either, since a supervised LM can skip the hypothesis update in both designs.

This is a breaking change that touches the `LearningModule` and `RecognitionStrategy` interfaces, every experiment config that sets `supervised_lm_ids`, and every termination Hydra config file.

# Rationale and alternatives

One alternative is to put the setting in the LM config instead of the experiment config. That would avoid having to match LM IDs between two parts of the config. I kept it in the experiment because the LM does not use the setting. Whether an LM's memory is updated at the end of an episode, and under which label, are decisions the experiment makes, and the experiment is the component that has the supervision labels. Additionally, LMs are built with Hydra's `instantiate`, so every key next to `_target_` in an LM config is passed to the LM's constructor. A setting placed there would become an LM state, which we don't want.

Another alternative is to use two booleans per LM, `update_memory` and `supervised`. `supervised` only means something when `update_memory` is true, so one of the four combinations has to be rejected. Supervising an LM without updating its memory may seem like a good idea to create baselines for experiments to simplify debugging, e.g., supervising the LL-LM to send the correct object and pose during parent training would bypass the inference in LL-LM, and vice versa. However, this would require providing the sensor location in the object's reference frame as part of the supervisory signal, which Monty does not do today.

A third is to give `lm_memory` a default value, so that configs only list the LMs that differ from it. The natural default is `unsupervised`, since that is where Monty is heading and the other two values exist for benchmarking. I recommend leaving the default out for now given the importance of understanding the effects of this setting on the experiment.

# Unresolved questions

The first question is which pose an unsupervised LM stores under when its result changes late in the episode. It could use the result at the end of the episode, or the result at the step where the object was first recognized. The first is simpler and uses more evidence. The second is more consistent with Monty's current unsupervised learning behavior.

A few test configs train and evaluate in one run, with LMs that learn in the first half and must not learn in the second. One `lm_memory` per run does not cover that. I see two options: split those tests into two runs, which is how the benchmarks already work, or allow `lm_memory` per phase.

The names `lm_memory`, `frozen`, `unsupervised`, and `supervised` are arbitrary and open for suggestions.

# Future possibilities

`supervised` and `frozen` are experiment settings. A supervised LM makes benchmarks easier to track, because we know which object each model belongs to and can measure inference against it. A frozen LM keeps those models fixed while we evaluate. In theory both should go away as we make progress on unsupervised learning, and we will be left with only unsupervised LMs. At this stage of the research we still need them for benchmark tracking and development.

A supervised LM could always do inference, and use the supervision label only when it stores the model. That would remove the last case where an LM does not infer, and a supervised LM could then vote and send output like any other. This is not needed today. Monty does not learn associations over voting connections in its graphs, so a supervised LM gains nothing from doing inference during learning. Compositional training is different, because the lower-level LMs have to infer for the higher-level LM to learn the associative connections.

Unsupervised inference is implemented as `MontyForNoResetEvidenceGraphMatching` and `NoResetEvidenceGraphLM`. It differs in which state gets reset between episodes, which is an experiment decision like the settings in this RFC. Moving it to the experiment would make unsupervised inference a config option. This is out of scope of this RFC.
