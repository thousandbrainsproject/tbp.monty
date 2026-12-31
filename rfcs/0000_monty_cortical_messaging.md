- Start Date: 2026-11-30
- RFC PR: (leave this empty, it will be filled in after RFC is merged)

NOTE: While this RFC process is document-based, you are encouraged to also include visual media to help convey your ideas.

# Summary

> A brief explanation of the feature.

This RFC describes the desired Cortical Message flow within Monty and a sequence of work to get there.

```mermaid
sequenceDiagram
    participant Environment@{type: boundary}
    box Monty
    participant Monty
    participant SMs@{type: collections} as Sensor Modules
    participant sm_locations
    participant sm_percepts
    participant sm_regions
    participant AS as Attention System
    participant LMs@{type: collections} as Learning Modules
    participant lm_percepts
    participant lm_contexts
    participant lm_votes
    participant lm_goals
    participant lm_regions
    participant MS as Motor System
    end
    par
    Monty-->>sm_locations: clear
    and
    Monty-->>sm_percepts: clear
    and
    Monty-->>sm_regions: clear
    end
    Environment->>SMs: Observations
    activate SMs
    SMs-->>SMs: process observation
    par
    SMs-->>sm_locations: Locations
    and
    SMs-->>sm_percepts: Percepts
    and
    SMs-->>sm_regions: Regions
    end
    deactivate SMs
    sm_regions-->>AS: Regions
    activate AS
    AS-->>AS: configure
    sm_percepts-->>AS: Percepts
    AS-->>AS: filter
    AS-->>sm_percepts: Percepts
    deactivate AS
    sm_locations-->>LMs: Locations
    activate LMs
    LMs-->>LMs: path integrate
    deactivate LMs
    sm_percepts-->>LMs: Percepts
    activate LMs
    loop inner loop 1..N
        par
        lm_percepts-->>LMs: Percepts
        and
        lm_contexts-->>LMs: Contexts
        and
        lm_votes-->>LMs: Votes
        end
        LMs-->>LMs: receive and process messages
        deactivate LMs
        par
        Monty-->>lm_percepts: clear
        and
        Monty-->>lm_contexts: clear
        and
        Monty-->>lm_votes: clear
        and
        Monty-->>lm_goals: clear
        and
        Monty-->>lm_regions: clear
        end
        activate LMs
        LMs-->>LMs: generate messages
        par
        LMs-->>lm_percepts: Percepts
        and
        LMs-->>lm_contexts: Contexts
        and
        LMs-->>lm_votes: Votes
        and
        LMs-->>lm_goals: Goals
        and
        LMs-->>lm_regions: Regions
        end
        deactivate LMs
    end
    lm_regions-->>AS: Regions
    activate AS
    AS-->>AS: configure
    lm_goals-->>AS: Goals
    AS-->>AS: filter
    AS-->>lm_goals: Goals
    deactivate AS
    lm_goals-->>MS: Goals
    activate MS
    MS->>Environment: Actions
    deactivate MS
```

# Motivation

> Why are we doing this? What use cases does it support? What is the expected outcome? Which metrics will this improve? What capabilities will it add?
>
> Please focus on explaining the motivation so that if this RFC is not accepted, the motivation could be used to develop alternative solutions. In other words, enumerate the constraints you are trying to solve without coupling them too closely to the solution you have in mind.

Up to now, each new message communication channel was added to Monty in order to support research goals, as needed. We had sensor module to learning module, learning module to learning module voting, and motor-only-steps that bypass learning module processing and complicate message format and message flow. To support salience, we added sensor module goals going to the motor system. Next, to support compositional object recognition, we implemented learning module to learning module bottom-up messaging. We then introduced the attention system filtering of both the sensor module goals and learning module goals. This brought in emitting an attention region message from sensor and learning modules. With the upcoming need for location-only messages with a separate path integration phase, top-down messages, removal of exploratory step, and an inner recurrence message loop between learning modules, the team is once again embarking to add message communication channels as needed for research.

Because message communication has been added piecemeal, it is difficult to learn and keep track of how messages flow through Monty for a newcomer and a Maintainer alike. The code that implements message communication is spread out across many files, uses inconsistent software patterns, and sometimes appears in unexpected or unrelated places (e.g., `step()` causes a side effect of calculating and storing goals on `self._goals` which Monty later reaches into and reads when `propose_goals()` is called). Related, the code is difficult to parallelize as it was not designed with parallel data flow in mind.

This RFC is an opportunity, with the benefit of experience and hindsight, to update the existing Cortical Message flow in Monty and facilitate upcoming top-down and inner recurrence messaging along with the option for future parallelization. The main goal is a clear data-flow pipeline for each Monty step that is straightforward to parallelize and separates Monty messaging from the details of sensor module, learning module, motor system, and attenion system implementations.

## Issues

Looks like even though hypotheses are displaced by location-only step, the `lm._update_possible_matches()` is not called and therefore `lm.current_mlh` is NEVER updated. So we can start drifiting super far away from where we were (recognized circle sticker but looking at square sticker) and still thinking mlh is circle sticker. Get stuck in exploratory mode. Once LM goes into exploratory mode MLH never changes.

The gate is in `EvidenceGraphLM.get_output()` in form of
```python
        pass_message = bool(
            self.buffer.get_currently_on_object()
            and self.terminal_state == "match"
            and self._mlh_on_model(mlh)
        )
```

Keep an eye out on percept.process_features_in_lm

## Monty Step

Configuration for all Monty message buffers is a map from receiver to one or more senders. This way, when Monty is about to step a module, it retrieves the senders from configuration and reads messages from the buffer (which itself is keyed by sender).

### Message buffer configuration

lm_contexts_inputs: Map(receiver_id, list[sender_id])
lm_contexts: Map((sender_id, input_channel), msg) # point-to-point
lm_percept: Map(sender_id, msg) # broadcast
lm_votes: Map(sender_id, msg) # broadcast / Map((sender_id, input_channel), msg) # point-to-point

algo:
   for lm in LMs
       sender_ids = lm_context_inputs[lm.id]
       msgs = []
       for sender_id in sender_ids:
         msgs.append(lm_contexts[(sender_id, lm.id)])
   end

```python
lm.receive_and_process_messages((Percept | None, Collection[Percept], Collection[Context], Collection[Votes]))
    -> (Percept | None, Collection[Context], Collection[Vote], Goal | None, Region | None)
        # bottom-up     # top-down           # vote
```

# Guide-level explanation

> Explain the proposal as if it was already included in Monty and you were teaching it to another Monty user. That generally means:
>
> - Introducing new named concepts.
> - Explaining the feature largely in terms of examples.
> - Explaining how Monty developers should *think* about the feature and how it should impact the way they use Monty. It should explain the impact as concretely as possible.
> - If applicable, provide sample error messages, deprecation warnings, or migration guidance.
> - If applicable, describe the differences between teaching this to existing Monty users and new Monty users.
> - If applicable, include pictures or other media if possible to visualize the idea.
> - If applicable, provide pseudo plots (even if hand-drawn) showing the intended impact on performance (e.g., the model converges quicker, accuracy is better, etc.).
> - Discuss how this impacts the ability to read, understand, and maintain Monty code. Code is read and modified far more often than written; will the proposed feature make code easier to maintain?
>
> Keep in mind that it may be appropriate to defer some details to the [Reference-level explanation](#reference-level-explanation) section.
>
> For implementation-oriented RFCs, this section should focus on how developer contributors should think about the change and give examples of its concrete impact. For administrative RFCs, this section should provide an example-driven introduction to the policy and explain its impact in concrete terms.

# Reference-level explanation

> This is the technical portion of the RFC. Explain the design in sufficient detail that:
>
> - Its interaction with other features is clear.
> - It is reasonably clear how the feature would be implemented.
> - Corner cases are dissected by example.
>
> The section should return to the examples from the previous section and explain more fully how the detailed proposal makes those examples work.

## Desired Effects

1. Support point-to-point message routing.

2. Message routing control is decoupled from Monty component (sensor modules, learning modules, attention system, motor system, etc.) implementations.

3. Zero message copy.

## Explicitly Not Constraints That May or May Not Be Retained

1. Historical exploratory step is a performance optimization.

2. Motor-only-step is a historical design choice to run multi-step actions through the main Monty step loop bypassing learning module processing.

## Overview

The following sequence diagram provides the outline of the intended message flow in Monty:

```mermaid
sequenceDiagram
    participant Environment@{type: boundary}
    box Monty
    participant Monty
    participant SMs@{type: collections} as Sensor Modules
    participant sm_locations
    participant sm_percepts
    participant sm_regions
    participant AS as Attention System
    participant LMs@{type: collections} as Learning Modules
    participant lm_percepts
    participant lm_contexts
    participant lm_votes
    participant lm_goals
    participant lm_regions
    participant MS as Motor System
    end
    par
    Monty-->>sm_locations: clear
    and
    Monty-->>sm_percepts: clear
    and
    Monty-->>sm_regions: clear
    end
    Environment->>SMs: Observations
    activate SMs
    SMs-->>SMs: process observation
    par
    SMs-->>sm_locations: Locations
    and
    SMs-->>sm_percepts: Percepts
    and
    SMs-->>sm_regions: Regions
    end
    deactivate SMs
    sm_regions-->>AS: Regions
    activate AS
    AS-->>AS: configure
    sm_percepts-->>AS: Percepts
    AS-->>AS: filter
    AS-->>sm_percepts: Percepts
    deactivate AS
    sm_locations-->>LMs: Locations
    activate LMs
    LMs-->>LMs: path integrate
    deactivate LMs
    sm_percepts-->>LMs: Percepts
    activate LMs
    loop inner loop 1..N
        par
        lm_percepts-->>LMs: Percepts
        and
        lm_contexts-->>LMs: Contexts
        and
        lm_votes-->>LMs: Votes
        end
        LMs-->>LMs: receive and process messages
        deactivate LMs
        par
        Monty-->>lm_percepts: clear
        and
        Monty-->>lm_contexts: clear
        and
        Monty-->>lm_votes: clear
        and
        Monty-->>lm_goals: clear
        and
        Monty-->>lm_regions: clear
        end
        activate LMs
        LMs-->>LMs: generate messages
        par
        LMs-->>lm_percepts: Percepts
        and
        LMs-->>lm_contexts: Contexts
        and
        LMs-->>lm_votes: Votes
        and
        LMs-->>lm_goals: Goals
        and
        LMs-->>lm_regions: Regions
        end
        deactivate LMs
    end
    lm_regions-->>AS: Regions
    activate AS
    AS-->>AS: configure
    lm_goals-->>AS: Goals
    AS-->>AS: filter
    AS-->>lm_goals: Goals
    deactivate AS
    lm_goals-->>MS: Goals
    activate MS
    MS->>Environment: Actions
    deactivate MS
```

# Drawbacks

> Why should we *not* do this? Please consider:
>
> - Implementation cost, both in terms of code size and complexity
> - Whether the proposed feature can be implemented outside of Monty
> - The impact on teaching people Monty
> - Integration of this feature with other existing and planned features
> - The cost of migrating existing Monty users (is it a breaking change?)
>
> There are tradeoffs to choosing any path. Please attempt to identify them here.

# Rationale and alternatives

> - Why is this design the best in the space of possible designs?
> - What other designs have been considered, and what is the rationale for not choosing them?
> - What is the impact of not doing this?

# Prior art and references

> Discuss prior art, both the good and the bad, in relation to this proposal.
> A few examples of what this can include are:
>
> - References
> - Does this functionality exist in other frameworks, and what experience has their community had?
> - Papers: Are there any published papers or great posts that discuss this? If you have some relevant papers to refer to, this can serve as a more detailed theoretical background.
> - Is this done by some other community and what were their experiences with it?
> - What lessons can we learn from what other communities have done here?
>
> This section is intended to encourage you as an author to think about the lessons from other frameworks and provide readers of your RFC with a fuller picture.
> If there is no prior art, that is fine. Your ideas are interesting to us, whether they are brand new or adaptations from other places.
>
> Note that while precedent set by other frameworks is some motivation, it does not on its own motivate an RFC.
> Please consider that Monty sometimes intentionally diverges from common approaches.

# Unresolved questions

> Optional, but suggested for first drafts.
>
> What parts of the design are still TBD?

# Future possibilities

> Optional.
>
> Think about what the natural extension and evolution of your proposal would
> be and how it would affect Monty and the Thousand Brains Project as a whole in a holistic way.
> Try to use this section as a tool to more fully consider all possible
> interactions with the Thousand Brains Project and Monty in your proposal.
> Also consider how this all fits into the future of Monty.
>
> This is also a good place to "dump ideas" if they are out of the scope of the
> RFC you are writing but otherwise related.
>
> If you have tried and cannot think of any future possibilities,
> you may simply state that you cannot think of anything.
>
> Note that having something written down in the future-possibilities section
> is not a reason to accept the current or a future RFC; such notes should be
> in the section on motivation or rationale in this or subsequent RFCs.
> The section merely provides additional information.
