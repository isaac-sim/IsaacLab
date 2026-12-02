# SPRI Examples

Both examples are written from the same notes. The project, numbers, and dates are illustrative.

Notes: a downstream library kept its simulation clock in float32 and it drifted 0.4 s over a 3-hour run, which fired scheduled wind gusts late and desynchronized worlds reset at different times. The library fixed it locally with a float64 clock. The physics engine's `State` has no time field, so every wrapper keeps its own clock. The proposal is a per-world float64 `State.world_time`. The open question is whether the engine or the caller advances it. A decision is needed before a release branch cut on Dec 15.

## Short Message to a Manager

> Every library built on the engine keeps its own simulation clock, because the engine has none. Ours drifted 0.4 s over a 3-hour run, enough to desynchronize scheduled disturbances; we fixed it on our side, but other wrappers will hit the same thing. We propose that the engine carry one shared high-precision clock per world, a small change. **We need the engine team's decision before the Dec 15 branch cut; can you get it on their agenda?** Details and the one open question are in the issue.

The first sentence is the Situation. The ask is bold and sits in the opening, not at the end.

## Opening of the Issue to the Engine Team

> **Title:** Add a per-world float64 `State.world_time`: decision needed before Dec 15
>
> **In 30 seconds**
>
> - The engine's `State` has no time field, so each library built on it keeps its own clock and resets it its own way.
> - A float32 clock drifts on long runs: one downstream library was 0.4 s off after 3 hours, which fired scheduled disturbances late and desynchronized worlds reset at different times. Each wrapper fixing this alone gives several clocks that disagree.
> - Proposal: `State.world_time`, float64, one value per world, reset by the engine with the world. One open question: does the engine or the caller advance it?
> - We need a yes or no, and engine or caller, before the Dec 15 branch cut. We can send the minimal PR.

The sections that follow ("Why a float32 clock drifts", "The proposal", "What we need from you") each open with a two-to-four-sentence SPRI before their details.
