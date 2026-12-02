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
> - Every library built on the engine keeps its own simulation clock, because the engine has none.
> - These clocks drift on long runs and disagree with each other, so timed events fire late.
> - We propose one high-precision clock per world, kept and reset by the engine.
> - We need your yes or no, and who advances the clock, before the Dec 15 branch cut.

The figures (0.4 s after 3 hours) and the field name go in the sections that follow: "Why a float32 clock drifts", "The proposal", and "What we need from you". Each opens with a two-to-four-sentence SPRI before its details.
